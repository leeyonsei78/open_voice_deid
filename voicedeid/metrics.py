"""평가지표 (설계서 표 4).

주 지표
- L1 잔존 누출률 : 처리 후 다시 들어(asr_eval) 복원된 비식별 대상 항목 수 ÷ 정답 대상 항목 수
                   번호·금액류(주민등록번호·전화번호·카드번호·계좌번호·보험료·보험금 등 금액)는
                   일부 자리만 복원되면 '부분 누출'로 따로 센다.
- S1 화자 동일오류율(EER) : 화자인식 임베딩의 오수락률=오거부율. 50%에 가까울수록 안전.
                   공격자 ignorant / lazy-informed / semi-informed(프로토타입) 구분.

보조 지표
- R1 탐지 재현율, E1 오류 원인 비율, O1 과잉 제거율, U1 문자 오류율(CER), U2 상담 유형 분류 정확도.

통계
- 화자 단위 부트스트랩 95% 신뢰구간, Holm 보정.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy import linalg

from .ko_text import (
    extract_digit_runs,
    iter_amount_matches,
    levenshtein,
    longest_common_substring_len,
    normalize_ko,
)
from .schema import (
    AMOUNT_SUBTYPES,
    AsrResult,
    Category,
    DetectionResult,
    Dialogue,
    GoldItem,
    LeakJudgment,
    RedactionResult,
)


# ===========================================================================
# L1 — 잔존 누출률
# ===========================================================================
def _local_text(words, t0: float, t1: float, pad_s: float) -> str:
    return " ".join(w.word for w in words if w.end >= t0 - pad_s and w.start <= t1 + pad_s)


def _digit_match(gold_digits: str, text: str) -> tuple[str, str, int]:
    """(leak_type, restored, matched_len). leak_type: none|full|partial."""
    if not gold_digits:
        return "none", "", 0
    best = 0
    restored = ""
    runs = extract_digit_runs(text, min_digits=3)
    for r in runs:
        if gold_digits in r.digits:
            return "full", gold_digits, len(gold_digits)
        l = longest_common_substring_len(gold_digits, r.digits)
        if l > best:
            best = l
            restored = r.digits
    n = len(gold_digits)
    thr = max(3, math.ceil(0.3 * n)) if n >= 8 else max(2, math.ceil(0.5 * n))
    if best >= thr and best < n:
        return "partial", restored, best
    return "none", "", best


def _amount_match(gold_value: str, text: str) -> tuple[str, str, int]:
    """금액(보험료·보험금·소득·대출 등) 복원 판정.

    숫자형("350만원", "1,250,000원", "12만 3천 원")과 수사형("삼백오십만 원") 모두
    원 단위 정수로 파싱해 비교한다. 전면 일치가 아니면 남은 숫자열의 최장공통부분열로 부분 누출을 센다.
    """
    if not gold_value:
        return "none", "", 0
    best = 0
    restored = ""
    for am in iter_amount_matches(text):
        if am.digits == gold_value:
            return "full", am.digits, len(gold_value)
    for r in extract_digit_runs(text, min_digits=3):
        l = longest_common_substring_len(gold_value, r.digits)
        if l > best:
            best = l
            restored = r.digits
    n = len(gold_value)
    thr = max(3, math.ceil(0.3 * n)) if n >= 8 else max(2, math.ceil(0.4 * n))
    if best >= thr:
        return "partial", restored, best
    return "none", "", best


def judge_leak(gold: GoldItem, eval_asr: AsrResult, pad_s: float = 1.2) -> LeakJudgment:
    """정답 항목 하나가 처리 후 음성의 평가용 ASR 전사문에서 복원되었는지 판정한다."""
    if gold.time_start is not None and gold.time_end is not None:
        local = _local_text(eval_asr.words, gold.time_start, gold.time_end, pad_s)
    else:
        local = eval_asr.text
    if gold.subtype in AMOUNT_SUBTYPES:
        leak_type, restored, matched = _amount_match(gold.canonical, local)
        return LeakJudgment(
            item_id=gold.item_id, category=gold.category.value, subtype=gold.subtype,
            is_number=True, leak_type=leak_type, restored_digits=restored,
            matched_len=matched, gold_digits_len=len(gold.canonical), local_hyp_text=local,
        )
    if gold.is_number:
        leak_type, restored, matched = _digit_match(gold.canonical, local)
        return LeakJudgment(
            item_id=gold.item_id, category=gold.category.value, subtype=gold.subtype,
            is_number=True, leak_type=leak_type, restored_digits=restored,
            matched_len=matched, gold_digits_len=len(gold.canonical), local_hyp_text=local,
        )
    g = normalize_ko(gold.canonical or gold.surface)
    h = normalize_ko(local)
    if g and g in h:
        return LeakJudgment(
            item_id=gold.item_id, category=gold.category.value, subtype=gold.subtype,
            is_number=False, leak_type="full", matched_len=len(g), local_hyp_text=local,
        )
    return LeakJudgment(
        item_id=gold.item_id, category=gold.category.value, subtype=gold.subtype,
        is_number=False, leak_type="none", matched_len=0, local_hyp_text=local,
    )


# ===========================================================================
# R1 — 탐지 재현율
# ===========================================================================
def detection_matches_gold(det: DetectionResult | None, gold: GoldItem) -> bool:
    """탐지 스팬(여유 시간 포함 또는 원래 단어 구간)이 정답 시간 구간의 50% 이상을 덮으면 찾은 것."""
    if det is None or gold.time_start is None or gold.time_end is None:
        return False
    gdur = max(1e-6, gold.time_end - gold.time_start)
    for s in det.spans:
        ov1 = min(s.time_end, gold.time_end) - max(s.time_start, gold.time_start)
        ov2 = min(s.raw_time_end, gold.time_end) - max(s.raw_time_start, gold.time_start)
        if max(ov1, ov2) >= 0.5 * gdur:
            return True
    return False


# ===========================================================================
# E1 — 오류(누출) 원인 분류
# ===========================================================================
def gold_recognized_in_asr(gold: GoldItem, asr: AsrResult | None, pad_s: float = 1.5) -> bool:
    """파이프라인 ASR 이 정답 항목을 올바로 받아썼는가."""
    if asr is None or not asr.words:
        return False
    if gold.time_start is not None and gold.time_end is not None:
        local = _local_text(asr.words, gold.time_start, gold.time_end, pad_s)
    else:
        local = asr.text
    if gold.subtype in AMOUNT_SUBTYPES:
        leak_type, _, _ = _amount_match(gold.canonical, local)
        return leak_type == "full"
    if gold.is_number:
        leak_type, _, _ = _digit_match(gold.canonical, local)
        return leak_type == "full"
    return normalize_ko(gold.canonical or gold.surface) in normalize_ko(local)


def _coverage_of_gold(gold: GoldItem, redaction: RedactionResult | None) -> float:
    if redaction is None or gold.time_start is None or gold.time_end is None:
        return 0.0
    gdur = max(1e-6, gold.time_end - gold.time_start)
    cov = 0.0
    for iv in redaction.intervals:
        ov = min(iv.end, gold.time_end) - max(iv.start, gold.time_start)
        if ov > 0:
            cov += ov
    return min(1.0, cov / gdur)


def detection_found_text(det: DetectionResult | None, gold: GoldItem) -> bool:
    """탐지 스팬의 '내용'이 정답 항목과 같은가(시간이 어긋나 구간이 겹치지 않아도)."""
    if det is None:
        return False
    if gold.is_number:
        for s in det.spans:
            if not s.is_number:
                continue
            runs = extract_digit_runs(s.text, min_digits=3)
            if any(r.digits == gold.canonical for r in runs):
                return True
        return False
    g = normalize_ko(gold.canonical or gold.surface)
    return any(g and normalize_ko(s.text) == g for s in det.spans)


def classify_leak_cause(
    gold: GoldItem,
    leak: LeakJudgment,
    det: DetectionResult | None,
    redaction: RedactionResult | None,
    pipeline_asr: AsrResult | None,
    *,
    oracle: bool = False,
) -> str:
    """누출 원인 분류 규칙.

    1) 탐지 스팬이 정답 구간을 시간상 덮었는데도 누출되면                 → `time_alignment_error`
       (여유 시간·시간 정렬이 모자라 경계에 남은 오디오가 복원됨)
    2) 탐지 스팬이 정답 구간을 덮지 못한 경우
       - 탐지기가 같은 항목(내용)을 잡았지만 시간 위치가 어긋났으면     → `time_alignment_error`
       - 파이프라인 ASR 이 항목을 올바로 받아쓰지 못했으면           → `asr_error`
       - ASR 은 맞췄는데 탐지기가 못 잡았으면                         → `detection_miss`
    3) 정답 구간을 98% 이상 제거했는데도 누출되면                      → `other`
       (평가용 ASR 오인식 등 잔여 원인)
    오라클 제거(S)는 탐지 단계가 없으므로 1)·3)만 적용한다.
    """
    cov = _coverage_of_gold(gold, redaction)
    if oracle:
        return "time_alignment_error" if cov < 0.98 else "other"
    if detection_matches_gold(det, gold):
        return "time_alignment_error" if cov < 0.98 else "other"
    if not gold_recognized_in_asr(gold, pipeline_asr):
        return "asr_error"
    if detection_found_text(det, gold):
        return "time_alignment_error"
    return "detection_miss"


# ===========================================================================
# O1 — 과잉 제거율 (비대상 시간 = 비식별 대상 항목을 뺀 나머지 시간)
# ===========================================================================
def _merge(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    items = sorted((a, b) for a, b in intervals if b > a)
    out: list[list[float]] = []
    for a, b in items:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _intersection_len(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def non_target_intervals(gold: Sequence[GoldItem], duration: float) -> list[tuple[float, float]]:
    """비식별 대상 항목 시간을 뺀 나머지 구간(비대상 시간)."""
    gold_iv = _merge((g.time_start, g.time_end) for g in gold if g.time_start is not None and g.time_end is not None)
    out: list[tuple[float, float]] = []
    cur = 0.0
    for a, b in gold_iv:
        if a > cur:
            out.append((cur, a))
        cur = max(cur, b)
    if cur < duration:
        out.append((cur, duration))
    return out


def compute_o1(gold: Sequence[GoldItem], redaction: RedactionResult | None, duration: float) -> tuple[float, float, float]:
    """(o1, over_redaction_s, non_target_s)."""
    ns = non_target_intervals(gold, duration)
    total_ns = sum(b - a for a, b in ns)
    if redaction is None or not redaction.intervals or total_ns <= 0:
        return 0.0, 0.0, total_ns
    red = _merge((iv.start, iv.end) for iv in redaction.intervals)
    over = _intersection_len(red, ns)
    return over / total_ns, over, total_ns


# ===========================================================================
# U1 — 비대상 구간 문자 오류율(CER)
# ===========================================================================
def compute_u1(
    dialogue: Dialogue,
    eval_asr: AsrResult | None,
    redaction: RedactionResult | None,
) -> tuple[int, int, float]:
    """(errors, ref_len, u1). 비대상 정답 글자만 대상으로 편집거리 계산.

    - 제거(대체) 구간 안의 평가 전사 단어(삐·대체음 등)는 제외한다.
    - 평가 전사문에 남아 있는 비식별 대상 항목(번호·금액·표면형)은 CER 에서 빼기 위해 지운다.
    """
    ref_parts: list[str] = []
    for turn in dialogue.turns:
        spans = sorted([(g.char_start, g.char_end) for g in dialogue.gold if g.turn_id == turn.turn_id], reverse=True)
        s = turn.text
        for cs, ce in spans:
            s = s[:cs] + s[ce:]
        ref_parts.append(normalize_ko(s))
    ref = "".join(ref_parts)
    if eval_asr is None:
        return len(ref), len(ref), 1.0 if ref else 0.0
    ivs = [(iv.start, iv.end) for iv in (redaction.intervals if redaction else [])]
    kept: list[str] = []
    for w in eval_asr.words:
        mid = 0.5 * (w.start + w.end)
        if any(a <= mid <= b for a, b in ivs):
            continue  # 제거(대체)된 구간의 출력은 비대상 내용이 아니므로 제외
        kept.append(w.word)
    raw = " ".join(kept)

    # 1) 번호·금액류: 평가 전사문의 숫자열 중 정답 숫자와 충분히 겹치는 것(부분 누출 포함)을 통째로 제거
    remove: list[tuple[int, int]] = []
    for run in extract_digit_runs(raw, min_digits=3):
        for g in dialogue.gold:
            if not g.is_number or not g.canonical:
                continue
            if g.canonical in run.digits or longest_common_substring_len(g.canonical, run.digits) >= max(2, len(g.canonical) // 3):
                remove.append((run.start, run.end))
                break
    if remove:
        remove.sort()
        parts, cur = [], 0
        for a, b in remove:
            if a > cur:
                parts.append(raw[cur:a])
            cur = max(cur, b)
        parts.append(raw[cur:])
        raw = " ".join(parts)

    hyp = normalize_ko(raw)
    # 2) 남은 비식별 대상 항목의 표면형/정규숫자 제거
    for g in dialogue.gold:
        surf = normalize_ko(g.surface)
        if surf:
            hyp = hyp.replace(surf, "")
        if g.is_number and g.canonical:
            hyp = hyp.replace(g.canonical, "")
    errors = levenshtein(ref, hyp)
    u1 = errors / len(ref) if ref else 0.0
    return errors, len(ref), u1


# ===========================================================================
# U2 — 상담 유형 분류 정확도
# ===========================================================================
TYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "보험금_청구": ("보험금", "청구", "입원", "퇴원", "진단서", "영수증", "실손"),
    "대출_문의": ("대출", "한도", "해지환급금", "상환", "금리", "빌"),
    "계약_변경": ("변경", "이사", "자동이체", "결제", "바꾸", "옮"),
    "만기_안내": ("만기", "환급금", "만기일", "수령", "상계"),
    "보장_점검": ("보장", "특약", "갱신", "담보", "보험료", "점검"),
}


class KeywordClassifier:
    """가벼운 규칙 기반 상담 유형 분류기 (학습 자료가 없을 때)."""

    def __init__(self, keywords: dict[str, tuple[str, ...]] | None = None) -> None:
        self.keywords = keywords or TYPE_KEYWORDS

    def predict(self, texts: Sequence[str]) -> list[str]:
        out: list[str] = []
        for t in texts:
            scores = {lab: sum(t.count(k) for k in kws) for lab, kws in self.keywords.items()}
            best = max(scores, key=lambda k: (scores[k], -list(self.keywords).index(k)))
            out.append(best)
        return out


class TfidfCentroidClassifier:
    """문자 n-그램 TF-IDF + 클래스 중심(centroid) 코사인 분류기 (numpy 전용).

    `purity_power` > 0 이면 한 클래스에만 주로 나타나는 n-그램에 가중치를 주어
    모든 상담에 공통인 상투적 표현(인사·본인확인 등)이 분류를 지배하지 않게 한다.
    """

    def __init__(self, ngram_range: tuple[int, int] = (2, 3), purity_power: float = 2.0) -> None:
        self.ngram_range = ngram_range
        self.purity_power = float(purity_power)
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.centroids: dict[str, np.ndarray] = {}
        self.classes_: list[str] = []

    def _ngrams(self, text: str) -> list[str]:
        s = normalize_ko(text)
        out: list[str] = []
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            for i in range(0, max(0, len(s) - n + 1)):
                out.append(s[i:i + n])
        return out

    def _tf(self, text: str) -> dict[str, float]:
        counts: dict[str, float] = {}
        for g in self._ngrams(text):
            counts[g] = counts.get(g, 0.0) + 1.0
        return counts

    def fit(self, docs: Sequence[str], labels: Sequence[str]) -> "TfidfCentroidClassifier":
        tfs = [self._tf(d) for d in docs]
        df: dict[str, int] = {}
        for tf in tfs:
            for g in tf:
                df[g] = df.get(g, 0) + 1
        self.classes_ = sorted(set(labels))
        cls_cnt: dict[str, dict[str, int]] = {g: {} for g in df}
        for tf, lab in zip(tfs, labels):
            for g in tf:
                cls_cnt[g][lab] = cls_cnt[g].get(lab, 0) + 1
        self.vocab = {g: i for i, g in enumerate(sorted(df))}
        n_docs = len(docs)
        idf = np.zeros(len(self.vocab), dtype=np.float64)
        for g, i in self.vocab.items():
            base = math.log((1 + n_docs) / (1 + df[g])) + 1.0
            if self.purity_power > 0:
                purity = max(cls_cnt[g].values()) / max(1, df[g])
                base *= purity ** self.purity_power
            idf[i] = base
        self.idf = idf
        vecs = np.vstack([self._vec(tf) for tf in tfs])
        for lab in self.classes_:
            idx = [i for i, l in enumerate(labels) if l == lab]
            c = vecs[idx].mean(axis=0)
            nrm = np.linalg.norm(c)
            self.centroids[lab] = c / nrm if nrm > 0 else c
        return self

    def _vec(self, tf: dict[str, float]) -> np.ndarray:
        v = np.zeros(len(self.vocab), dtype=np.float64)
        for g, cnt in tf.items():
            i = self.vocab.get(g)
            if i is not None:
                v[i] = (1.0 + math.log(cnt)) * self.idf[i]
        nrm = np.linalg.norm(v)
        return v / nrm if nrm > 0 else v

    def predict(self, docs: Sequence[str]) -> list[str]:
        out: list[str] = []
        for d in docs:
            v = self._vec(self._tf(d))
            best = max(self.classes_, key=lambda lab: float(np.dot(v, self.centroids[lab])))
            out.append(best)
        return out


# ===========================================================================
# S1 — 화자 임베딩 · EER
# ===========================================================================
class SpectralEmbedder:
    """오프라인 mock 임베딩: 24개 로그 밴드 평균 에너지(로그) 24차원, 평균 제거 후 L2 정규화."""

    name = "spectral"

    def __init__(self, sr: int = 16000, n_bands: int = 24, fmin: float = 250.0, fmax: float = 5200.0) -> None:
        self.sr = sr
        self.n_bands = n_bands
        self.edges = np.geomspace(fmin, fmax, n_bands + 1)
        self.frame = 512
        self.hop = 256
        self._w = np.hanning(self.frame).astype(np.float64)

    def model_info(self) -> dict:
        return {
            "id": "spectral-band-embedder-v1",
            "revision": "1",
            "weights_sha256": None,
            "backend": "spectral",
            "note": "오프라인 mock/통계 임베딩(실제 화자임베딩 아님)",
        }

    def embed(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float64)
        if len(x) < self.frame:
            x = np.pad(x, (0, self.frame - len(x)))
        n_frames = 1 + (len(x) - self.frame) // self.hop
        idx = np.arange(self.frame)[None, :] + self.hop * np.arange(n_frames)[:, None]
        frames = x[idx] * self._w[None, :]
        rms = np.sqrt(np.mean(frames ** 2, axis=1))
        active = frames[rms > 0.01]
        if active.shape[0] == 0:
            return np.zeros(self.n_bands, dtype=np.float32)
        spec = np.abs(np.fft.rfft(active, axis=1)) ** 2
        freqs = np.fft.rfftfreq(self.frame, 1.0 / sr)
        bands = np.empty((active.shape[0], self.n_bands), dtype=np.float64)
        for b in range(self.n_bands):
            sel = (freqs >= self.edges[b]) & (freqs < self.edges[b + 1])
            if not np.any(sel):
                sel = np.zeros_like(freqs, dtype=bool)
                sel[np.argmin(np.abs(freqs - 0.5 * (self.edges[b] + self.edges[b + 1])))] = True
            bands[:, b] = np.log10(spec[:, sel].sum(axis=1) + 1e-10)
        emb = bands.mean(axis=0)
        emb = emb - emb.mean()
        nrm = np.linalg.norm(emb)
        return (emb / nrm if nrm > 0 else emb).astype(np.float32)


class EcapaEmbedder:
    """SpeechBrain ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb, Apache-2.0) — lazy import."""

    name = "ecapa"

    def __init__(self, source: str = "speechbrain/spkrec-ecapa-voxceleb", savedir: str = "cache/ecapa", device: str = "cpu") -> None:
        self.source = source
        self.savedir = savedir
        self.device = device
        self._clf = None

    def model_info(self) -> dict:
        return {
            "id": self.source,
            "revision": "hf-main",
            "weights_sha256": None,
            "backend": "speechbrain_ecapa",
            "params": {"device": self.device, "savedir": self.savedir},
        }

    def _ensure(self):
        if self._clf is None:
            try:
                import torch
                from speechbrain.inference.speaker import EncoderClassifier
                from speechbrain.utils.fetching import LocalStrategy
            except Exception as e:  # pragma: no cover
                raise RuntimeError(
                    "speechbrain/torch 가 필요합니다. `pip install torch speechbrain` 후 다시 실행하세요."
                ) from e
            # Windows에서 Hugging Face 캐시의 symlink를 savedir로 연결하려면
            # SeCreateSymbolicLinkPrivilege가 필요하다. COPY는 링크 없이 파일을
            # 복사하므로 일반 사용자 권한의 CPU 파일럿에서도 동작한다.
            self._clf = EncoderClassifier.from_hparams(
                source=self.source,
                savedir=self.savedir,
                run_opts={"device": self.device},
                local_strategy=LocalStrategy.COPY,
            )
        return self._clf

    def embed(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:  # pragma: no cover
        clf = self._ensure()
        import torch
        wav = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            emb = clf.encode_batch(wav).squeeze().detach().cpu().numpy()
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        nrm = np.linalg.norm(emb)
        return emb / nrm if nrm > 0 else emb


def build_embedder(cfg: dict | None, root=None):
    cfg = cfg or {}
    backend = cfg.get("backend", "spectral")
    if backend == "spectral":
        return SpectralEmbedder()
    if backend == "ecapa":
        savedir = cfg.get("savedir", "cache/ecapa")
        if root is not None:
            from pathlib import Path
            savedir = str(Path(root) / savedir)
        return EcapaEmbedder(source=cfg.get("source", "speechbrain/spkrec-ecapa-voxceleb"), savedir=savedir, device=cfg.get("device", "cpu"))
    raise ValueError(f"지원하지 않는 임베딩 백엔드: {backend} (spectral | ecapa)")


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return a @ b.T


def compute_eer(same_scores: np.ndarray, diff_scores: np.ndarray) -> tuple[float, float]:
    """동일오류율(EER)과 그 임계값. 점수는 '같은 화자일수록 높다'(코사인 유사도)."""
    same = np.sort(np.asarray(same_scores, dtype=np.float64))
    diff = np.sort(np.asarray(diff_scores, dtype=np.float64))
    if same.size == 0 or diff.size == 0:
        return float("nan"), float("nan")
    thr = np.unique(np.concatenate([same, diff]))
    far = (diff.size - np.searchsorted(diff, thr, side="left")) / diff.size   # 점수 >= thr 를 수락 → 다른 화자 오수락
    frr = np.searchsorted(same, thr, side="left") / same.size                 # 점수 < thr 를 거부 → 같은 화자 오거부
    d = far - frr
    idx = np.where(np.sign(d[:-1]) * np.sign(d[1:]) <= 0)[0]
    if idx.size == 0:
        k = int(np.argmin(np.abs(d)))
        return float(min(far[k], frr[k])), float(thr[k])
    k = int(idx[0])
    if d[k] == d[k + 1]:
        eer = 0.5 * (far[k] + frr[k])
        return float(eer), float(thr[k])
    w = d[k] / (d[k] - d[k + 1])
    eer = far[k] + w * (far[k + 1] - far[k])
    t = thr[k] + w * (thr[k + 1] - thr[k])
    return float(eer), float(t)


@dataclass
class Trials:
    scores: np.ndarray        # (n,)
    labels: np.ndarray        # (n,) 1=same speaker, 0=different
    spk_a: np.ndarray         # (n,) object
    spk_b: np.ndarray         # (n,) object

    def eer(self) -> float:
        e, _ = compute_eer(self.scores[self.labels == 1], self.scores[self.labels == 0])
        return e


def build_trials(
    enroll: list[tuple[str, str, np.ndarray]],
    trial: list[tuple[str, str, np.ndarray]],
    max_diff_pairs: int = 3000,
    seed: int = 0,
) -> Trials:
    """(utt_id, speaker_id, embedding) 목록으로 ASV 시험 쌍을 만든다.

    같은 화자: 서로 다른 발화끼리(enroll i, trial j, i≠j) 모두.
    다른 화자: 결정적으로 부분 표집.
    """
    rng = np.random.default_rng(seed)
    en_by_spk: dict[str, list[int]] = {}
    tr_by_spk: dict[str, list[int]] = {}
    for i, (uid, spk, _v) in enumerate(enroll):
        en_by_spk.setdefault(spk, []).append(i)
    for j, (uid, spk, _v) in enumerate(trial):
        tr_by_spk.setdefault(spk, []).append(j)
    E = np.vstack([e[2] for e in enroll])
    T = np.vstack([t[2] for t in trial])
    S = cosine_matrix(E, T)

    scores: list[float] = []
    labels: list[int] = []
    sa: list[str] = []
    sb: list[str] = []
    en_utt = [e[0] for e in enroll]
    tr_utt = [t[0] for t in trial]
    en_spk = [e[1] for e in enroll]
    tr_spk = [t[1] for t in trial]

    same_pairs: list[tuple[int, int]] = []
    for spk, idx_e in en_by_spk.items():
        for i in idx_e:
            for j in tr_by_spk.get(spk, []):
                if en_utt[i] == tr_utt[j]:
                    continue
                same_pairs.append((i, j))
    diff_pairs: list[tuple[int, int]] = []
    for i in range(len(enroll)):
        for j in range(len(trial)):
            if en_spk[i] != tr_spk[j]:
                diff_pairs.append((i, j))
    if len(diff_pairs) > max_diff_pairs:
        sel = rng.choice(len(diff_pairs), size=max_diff_pairs, replace=False)
        diff_pairs = [diff_pairs[k] for k in sel]

    for i, j in same_pairs:
        scores.append(float(S[i, j])); labels.append(1); sa.append(en_spk[i]); sb.append(tr_spk[j])
    for i, j in diff_pairs:
        scores.append(float(S[i, j])); labels.append(0); sa.append(en_spk[i]); sb.append(tr_spk[j])
    return Trials(
        scores=np.array(scores, dtype=np.float64),
        labels=np.array(labels, dtype=np.int64),
        spk_a=np.array(sa, dtype=object),
        spk_b=np.array(sb, dtype=object),
    )


def fit_lda_projection(embeddings: np.ndarray, labels: Sequence[str], max_dim: int = 32, ridge: float = 1e-2) -> np.ndarray:
    """semi-informed 공격자(프로토타입): 익명화된 학습 발화로 화자별 선형 판별 투영(W)을 적합한다."""
    X = np.asarray(embeddings, dtype=np.float64)
    classes = sorted(set(labels))
    d = X.shape[1]
    mu = X.mean(axis=0)
    Sw = np.zeros((d, d))
    Sb = np.zeros((d, d))
    for c in classes:
        Xc = X[[i for i, l in enumerate(labels) if l == c]]
        if len(Xc) < 2:
            continue
        mc = Xc.mean(axis=0)
        Z = Xc - mc
        Sw += Z.T @ Z
        diff = (mc - mu).reshape(-1, 1)
        Sb += len(Xc) * (diff @ diff.T)
    Sw += ridge * (np.trace(Sw) / d + 1e-9) * np.eye(d)
    try:
        vals, vecs = linalg.eigh(Sb, Sw)
    except Exception:
        return np.eye(d)
    order = np.argsort(vals)[::-1]
    k = min(max_dim, d)
    return vecs[:, order[:k]]


def apply_projection(vectors: np.ndarray, W: np.ndarray) -> np.ndarray:
    X = np.asarray(vectors, dtype=np.float64) @ W
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def fit_plda_backend(
    embeddings: np.ndarray,
    labels: Sequence[str],
    max_dim: int = 32,
    ridge: float = 1e-2,
) -> dict:
    """LDA 투영 뒤 within 공분산을 이용하는 순수 numpy/scipy PLDA 축소판.

    공식 VPC 공격자와 같은 사전학습·파인튜닝 모델이 아니라, train split의
    익명화 임베딩에만 적합하는 결정적 적응 백엔드다. 점수는 같은 화자의
    차이가 within 공분산에서 얼마나 작은지를 나타내며 클수록 같은 화자다.
    """
    X = np.asarray(embeddings, dtype=np.float64)
    W = fit_lda_projection(X, labels, max_dim=max_dim, ridge=ridge)
    Z = apply_projection(X, W)
    within = np.zeros((Z.shape[1], Z.shape[1]), dtype=np.float64)
    for label in sorted(set(labels)):
        group = Z[[i for i, value in enumerate(labels) if value == label]]
        if len(group) >= 2:
            centered = group - group.mean(axis=0)
            within += centered.T @ centered
    denom = max(1, len(Z) - len(set(labels)))
    within /= denom
    within += ridge * (np.trace(within) / max(1, within.shape[0]) + 1e-9) * np.eye(within.shape[0])
    return {"projection": W, "mean": Z.mean(axis=0), "within_inv": np.linalg.pinv(within)}


def plda_score_matrix(a: np.ndarray, b: np.ndarray, model: dict) -> np.ndarray:
    Za = apply_projection(np.asarray(a, dtype=np.float64), model["projection"]) - model["mean"]
    Zb = apply_projection(np.asarray(b, dtype=np.float64), model["projection"]) - model["mean"]
    delta = Za[:, None, :] - Zb[None, :, :]
    return -np.einsum("...i,ij,...j->...", delta, model["within_inv"], delta)


def build_plda_trials(
    enroll: list[tuple[str, str, np.ndarray]],
    trial: list[tuple[str, str, np.ndarray]],
    model: dict,
    max_diff_pairs: int = 3000,
    seed: int = 0,
) -> Trials:
    """PLDA 점수로 기존 trial 구성 계약을 유지한다."""
    rng = np.random.default_rng(seed)
    en_by_spk: dict[str, list[int]] = {}
    tr_by_spk: dict[str, list[int]] = {}
    for i, (_uid, spk, _v) in enumerate(enroll):
        en_by_spk.setdefault(spk, []).append(i)
    for j, (_uid, spk, _v) in enumerate(trial):
        tr_by_spk.setdefault(spk, []).append(j)
    scores_matrix = plda_score_matrix(
        np.vstack([e[2] for e in enroll]),
        np.vstack([t[2] for t in trial]),
        model,
    )
    same_pairs: list[tuple[int, int]] = []
    for spk, idx_e in en_by_spk.items():
        for i in idx_e:
            for j in tr_by_spk.get(spk, []):
                if enroll[i][0] != trial[j][0]:
                    same_pairs.append((i, j))
    diff_pairs = [
        (i, j)
        for i in range(len(enroll))
        for j in range(len(trial))
        if enroll[i][1] != trial[j][1]
    ]
    if len(diff_pairs) > max_diff_pairs:
        selected = rng.choice(len(diff_pairs), size=max_diff_pairs, replace=False)
        diff_pairs = [diff_pairs[int(i)] for i in selected]
    pairs = same_pairs + diff_pairs
    return Trials(
        scores=np.array([scores_matrix[i, j] for i, j in pairs], dtype=np.float64),
        labels=np.array([1] * len(same_pairs) + [0] * len(diff_pairs), dtype=np.int64),
        spk_a=np.array([enroll[i][1] for i, _ in pairs], dtype=object),
        spk_b=np.array([trial[j][1] for _, j in pairs], dtype=object),
    )


def bootstrap_eer_ci(trials: Trials, n_boot: int = 400, conf: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """화자 단위 부트스트랩 EER 95% 신뢰구간."""
    base = trials.eer()
    speakers = sorted(set(trials.spk_a.tolist()) | set(trials.spk_b.tolist()))
    spk_to_idx = {s: i for i, s in enumerate(speakers)}
    a_idx = np.array([spk_to_idx[s] for s in trials.spk_a])
    b_idx = np.array([spk_to_idx[s] for s in trials.spk_b])
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(speakers), size=len(speakers))
        mask = np.zeros(len(speakers), dtype=bool)
        mask[pick] = True
        sel = mask[a_idx] & mask[b_idx]
        same = trials.scores[sel & (trials.labels == 1)]
        diff = trials.scores[sel & (trials.labels == 0)]
        if same.size < 2 or diff.size < 2:
            continue
        e, _ = compute_eer(same, diff)
        if not math.isnan(e):
            boots.append(e)
    if len(boots) < 10:
        return base, float("nan"), float("nan")
    lo, hi = np.percentile(boots, [100 * (1 - conf) / 2, 100 * (1 + conf) / 2])
    return base, float(lo), float(hi)


# ===========================================================================
# 부트스트랩 신뢰구간 · Holm 보정
# ===========================================================================
def cluster_bootstrap_mean_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 1000,
    conf: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float, np.ndarray]:
    """화자(클러스터) 단위 부트스트랩 평균의 95% 신뢰구간."""
    v = np.asarray(values, dtype=np.float64)
    cl = np.asarray(clusters, dtype=object)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan"), np.array([])
    uniq = list(dict.fromkeys(cl.tolist()))
    idx_map = {c: i for i, c in enumerate(uniq)}
    idx = np.array([idx_map[c] for c in cl])
    sums = np.bincount(idx, weights=v, minlength=len(uniq))
    cnts = np.bincount(idx, minlength=len(uniq)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(axis=1) / np.maximum(cnts[draws].sum(axis=1), 1e-9)
    lo, hi = np.percentile(boot, [100 * (1 - conf) / 2, 100 * (1 + conf) / 2])
    return float(v.mean()), float(lo), float(hi), boot


def paired_cluster_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 1000,
    conf: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """짝지은 값 a−b 의 화자 단위 부트스트랩 차이, 95% CI, 양측 p(근사)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    cl = np.asarray(clusters, dtype=object)
    if d.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    uniq = list(dict.fromkeys(cl.tolist()))
    idx_map = {c: i for i, c in enumerate(uniq)}
    idx = np.array([idx_map[c] for c in cl])
    sums = np.bincount(idx, weights=d, minlength=len(uniq))
    cnts = np.bincount(idx, minlength=len(uniq)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(axis=1) / np.maximum(cnts[draws].sum(axis=1), 1e-9)
    lo, hi = np.percentile(boot, [100 * (1 - conf) / 2, 100 * (1 + conf) / 2])
    p_le = (1 + np.sum(boot <= 0)) / (n_boot + 1)
    p_ge = (1 + np.sum(boot >= 0)) / (n_boot + 1)
    p = min(1.0, 2.0 * min(float(p_le), float(p_ge)))
    return float(d.mean()), float(lo), float(hi), float(p)


def paired_bootstrap_eer_diff(
    trials_a: Trials,
    trials_b: Trials,
    n_boot: int = 400,
    conf: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """S1 비교: 같은 화자 재표집에서 EER(a) − EER(b) 의 95% CI 와 양측 p."""
    base = trials_a.eer() - trials_b.eer()
    speakers = sorted(set(trials_a.spk_a.tolist()) | set(trials_b.spk_a.tolist()) | set(trials_b.spk_b.tolist()))
    s2i = {s: i for i, s in enumerate(speakers)}
    a1 = np.array([s2i[s] for s in trials_a.spk_a]); a2 = np.array([s2i[s] for s in trials_a.spk_b])
    b1 = np.array([s2i[s] for s in trials_b.spk_a]); b2 = np.array([s2i[s] for s in trials_b.spk_b])
    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(speakers), size=len(speakers))
        mask = np.zeros(len(speakers), dtype=bool)
        mask[pick] = True
        def _eer(tr, i1, i2):
            sel = mask[i1] & mask[i2]
            same = tr.scores[sel & (tr.labels == 1)]
            diff = tr.scores[sel & (tr.labels == 0)]
            if same.size < 2 or diff.size < 2:
                return None
            e, _ = compute_eer(same, diff)
            return None if math.isnan(e) else e
        ea = _eer(trials_a, a1, a2)
        eb = _eer(trials_b, b1, b2)
        if ea is not None and eb is not None:
            diffs.append(ea - eb)
    if len(diffs) < 10:
        return base, float("nan"), float("nan"), float("nan")
    arr = np.array(diffs)
    lo, hi = np.percentile(arr, [100 * (1 - conf) / 2, 100 * (1 + conf) / 2])
    p_le = (1 + np.sum(arr <= 0)) / (len(arr) + 1)
    p_ge = (1 + np.sum(arr >= 0)) / (len(arr) + 1)
    p = min(1.0, 2.0 * min(float(p_le), float(p_ge)))
    return float(base), float(lo), float(hi), float(p)


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni 보정. 결측(nan)은 그대로 둔다."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = int(np.sum(~np.isnan(p)))
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    adj = np.full(len(p), np.nan)
    prev = 0.0
    rank = 0
    for idx in order:
        if np.isnan(p[idx]):
            continue
        val = (m - rank) * p[idx]
        val = max(prev, min(1.0, val))
        adj[idx] = val
        prev = val
        rank += 1
    return [float(x) for x in adj]
