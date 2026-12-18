"""음성인식 (ASR) 백엔드.

- mock            : 오프라인 테스트용. MockTts 가 만든 글자별 톤 칩을 실제로 해독한 뒤
                    인식 오류(치환·삭제·삽입)·단어 신뢰도·시간 지터를 모의한다.
                    같은 오디오·같은 설정 → 같은 결과(오디오 해시로 seed 결정).
- faster_whisper  : word_timestamps=True, language='ko', vad_filter 지원 (lazy import).

파이프라인용 `asr_pipeline` 과 누출 평가용 `asr_eval` 은 서로 다른 모델/설정으로 따로 지정한다.
(평가용 모델은 처리에 쓰지 않은 모델이어야 한다.)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .schema import AsrResult, AsrWord
from .tts import (
    ACTIVE_RMS_THRESHOLD,
    B1_COUNT,
    B1_START,
    B2_COUNT,
    B2_START,
    CHIP_SAMPLES,
    CODE_BINS,
    N_SYMBOLS,
    SR,
    codebook,
    symbol_from_id,
)

# 오류 모의용 흔한 한글 음절 풀
_SYLLABLES = list("가나다라마바사아자차카타파하고노누두루무부수우주추쿠투푸흐기니디리미비시이지치키티피히요어으아에오우은는을를의도만원사람집일이삼")


class AsrBackendError(RuntimeError):
    pass


def attach_char_offsets(asr: AsrResult) -> AsrResult:
    """단어 목록으로부터 일관된 text(' '.join)와 단어별 글자 위치(char_start/char_end)를 채운다."""
    parts: list[str] = []
    cursor = 0
    for w in asr.words:
        tok = w.word.strip()
        if cursor > 0:
            cursor += 1  # 공백 1칸
        w.char_start = cursor
        w.char_end = cursor + len(tok)
        parts.append(tok)
        cursor += len(tok)
    asr.text = " ".join(parts)
    return asr


class MockAsr:
    """글자별 톤 칩을 해독하는 mock ASR + 인식 오류 모의."""

    def __init__(
        self,
        name: str = "pipeline",
        sr: int = SR,
        char_sub_rate: float = 0.035,
        char_del_rate: float = 0.006,
        char_ins_rate: float = 0.005,
        word_prob_mean: float = 0.88,
        word_prob_sd: float = 0.06,
        low_conf_word_rate: float = 0.08,
        low_conf_drop: float = 0.25,
        time_jitter_s: float = 0.045,
        seed_salt: str | None = None,
        mag_threshold: float = 2.5,
        time_jitter_outlier_rate: float = 0.0,
        time_jitter_outlier_s: float = 0.18,
    ) -> None:
        self.name = name
        self.sr = sr
        self.char_sub_rate = char_sub_rate
        self.char_del_rate = char_del_rate
        self.char_ins_rate = char_ins_rate
        self.word_prob_mean = word_prob_mean
        self.word_prob_sd = word_prob_sd
        self.low_conf_word_rate = low_conf_word_rate
        self.low_conf_drop = low_conf_drop
        self.time_jitter_s = time_jitter_s
        self.time_jitter_outlier_rate = float(time_jitter_outlier_rate)
        self.time_jitter_outlier_s = float(time_jitter_outlier_s)
        self.seed_salt = seed_salt or f"mock-asr-{name}"
        self.mag_threshold = float(mag_threshold)
        freqs, _ = codebook()
        n = np.arange(CHIP_SAMPLES, dtype=np.float64)
        # Hann 창을 씌운 복소 기저 (앞뒤 칩의 잔향·누설을 줄임)
        self._win = np.hanning(CHIP_SAMPLES).astype(np.float32)
        self._basis = (np.exp(-2j * np.pi * freqs[:, None] * n[None, :] / self.sr) * self._win[None, :]).astype(np.complex64)

    def model_info(self) -> dict:
        return {
            "id": f"mock-asr-tone-decoder[{self.name}]",
            "revision": "1",
            "weights_sha256": None,
            "backend": "mock",
            "params": {
                "char_sub_rate": self.char_sub_rate,
                "char_del_rate": self.char_del_rate,
                "char_ins_rate": self.char_ins_rate,
                "time_jitter_s": self.time_jitter_s,
                "time_jitter_outlier_rate": self.time_jitter_outlier_rate,
                "time_jitter_outlier_s": self.time_jitter_outlier_s,
                "seed_salt": self.seed_salt,
            },
        }

    # ---- 실제 해독 -------------------------------------------------------
    def _decode_blocks(self, audio: np.ndarray) -> list[tuple[str, float, float]]:
        """오디오에서 (단어, start, end) 목록을 해독한다."""
        if audio.size == 0:
            return []
        onset = np.argmax(np.abs(audio) > 0.05)
        if np.abs(audio[onset]) <= 0.05:
            return []
        n_blocks = (len(audio) - onset) // CHIP_SAMPLES
        if n_blocks <= 0:
            return []
        blocks = audio[onset: onset + n_blocks * CHIP_SAMPLES].reshape(n_blocks, CHIP_SAMPLES)
        rms = np.sqrt(np.mean(blocks.astype(np.float64) ** 2, axis=1))
        active_idx = np.where(rms > ACTIVE_RMS_THRESHOLD)[0]
        if active_idx.size == 0:
            return []
        X = (blocks[active_idx] * self._win[None, :]).astype(np.complex64) @ self._basis.T  # (n_active, CODE_BINS)
        mag = np.abs(X)
        m1 = mag[:, B1_START:B1_START + B1_COUNT]
        m2 = mag[:, B2_START:B2_START + B2_COUNT]
        b1 = np.argmax(m1, axis=1)
        b2 = np.argmax(m2, axis=1)
        v1 = m1[np.arange(len(b1)), b1]
        v2 = m2[np.arange(len(b2)), b2]
        sid = b1 * B2_COUNT + b2
        accepted = (v1 >= self.mag_threshold) & (v2 >= self.mag_threshold) & (sid < N_SYMBOLS)

        words: list[tuple[str, float, float]] = []
        cur: list[str] = []
        cur_start = None
        cur_end = None
        prev_block = None
        for k, blk in enumerate(active_idx):
            contiguous = prev_block is not None and blk == prev_block + 1
            if not accepted[k]:
                if cur:
                    words.append(("".join(cur), cur_start, cur_end))
                    cur, cur_start, cur_end = [], None, None
                prev_block = blk
                continue
            if cur and not contiguous:
                words.append(("".join(cur), cur_start, cur_end))
                cur, cur_start, cur_end = [], None, None
            ch = symbol_from_id(int(sid[k])) or ""
            if not ch:
                prev_block = blk
                continue
            if not cur:
                cur_start = (onset + int(blk) * CHIP_SAMPLES) / self.sr
            cur.append(ch)
            cur_end = (onset + (int(blk) + 1) * CHIP_SAMPLES) / self.sr
            prev_block = blk
        if cur:
            words.append(("".join(cur), cur_start, cur_end))
        return words

    # ---- 오류 모의 -------------------------------------------------------
    def _rng(self, audio: np.ndarray) -> np.random.Generator:
        q = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16).tobytes()
        h = hashlib.sha256(self.seed_salt.encode("utf-8") + q).digest()
        return np.random.default_rng(int.from_bytes(h[:8], "big"))

    def _corrupt(self, word: str, rng: np.random.Generator) -> str:
        out: list[str] = []
        for ch in word:
            r = rng.random()
            if r < self.char_del_rate:
                continue
            if r < self.char_del_rate + self.char_sub_rate:
                out.append(_SYLLABLES[int(rng.integers(0, len(_SYLLABLES)))])
                continue
            out.append(ch)
            if rng.random() < self.char_ins_rate:
                out.append(_SYLLABLES[int(rng.integers(0, len(_SYLLABLES)))])
        return "".join(out)

    def transcribe(self, audio: np.ndarray, sr: int = SR) -> AsrResult:
        audio = np.asarray(audio, dtype=np.float32)
        decoded = self._decode_blocks(audio)
        rng = self._rng(audio)
        words: list[AsrWord] = []
        dur = len(audio) / self.sr
        for wtext, ws, we in decoded:
            corrupted = self._corrupt(wtext, rng)
            prob = float(np.clip(rng.normal(self.word_prob_mean, self.word_prob_sd), 0.3, 0.999))
            if rng.random() < self.low_conf_word_rate:
                prob = float(max(0.05, prob - self.low_conf_drop))
            had_err = corrupted != wtext or corrupted == ""
            if had_err:
                prob = float(max(0.05, prob - 0.12))
            j1 = rng.normal(0.0, self.time_jitter_s)
            j2 = rng.normal(0.0, self.time_jitter_s)
            # 단어 타임스탬프가 크게 틀리는 경우(어려운 단어·경계)를 모의
            if self.time_jitter_outlier_rate > 0 and rng.random() < self.time_jitter_outlier_rate:
                mag = rng.uniform(0.6, 1.2) * self.time_jitter_outlier_s
                if rng.random() < 0.5:
                    j1 += mag
                else:
                    j2 -= mag
            s = float(np.clip(ws + j1, 0.0, dur))
            e = float(np.clip(we + j2, s + 0.005, dur + 0.5))
            if corrupted:
                words.append(AsrWord(word=corrupted, start=round(s, 4), end=round(e, 4), prob=round(prob, 4)))
        res = AsrResult(text="", words=words, language="ko", model_id=self.model_info()["id"], duration=round(dur, 4))
        return attach_char_offsets(res)


class FasterWhisperAsr:
    """faster-whisper 백엔드 (lazy import). word_timestamps=True, language='ko', vad_filter."""

    def __init__(
        self,
        model_name: str = "small",
        device: str = "auto",
        compute_type: str = "int8",
        beam_size: int = 5,
        vad_filter: bool = True,
        language: str = "ko",
        revision: str = "hf-main",
        download_root: str | None = None,
        name: str = "faster_whisper",
    ) -> None:
        self.name = name
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.language = language
        self.revision = revision
        self.download_root = download_root
        self._model = None

    def model_info(self) -> dict:
        return {
            "id": f"faster-whisper:{self.model_name}",
            "revision": self.revision,
            "weights_sha256": None,  # 가중치 해시는 manifest 가 로컬 캐시에서 best-effort 로 채운다
            "backend": "faster_whisper",
            "params": {
                "device": self.device,
                "compute_type": self.compute_type,
                "beam_size": self.beam_size,
                "vad_filter": self.vad_filter,
                "language": self.language,
            },
        }

    def _ensure(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except Exception as e:  # pragma: no cover
                raise AsrBackendError(
                    "faster-whisper 가 설치되어 있지 않습니다. `pip install faster-whisper` 후 다시 실행하세요."
                ) from e
            try:
                self._model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                    download_root=self.download_root,
                )
            except Exception as e:  # pragma: no cover
                raise AsrBackendError(f"faster-whisper 모델 로드 실패 ({self.model_name}): {e}") from e
        return self._model

    def transcribe(self, audio: np.ndarray, sr: int = SR) -> AsrResult:
        if sr != 16000:
            raise AsrBackendError("faster-whisper 는 16k mono 입력만 지원합니다.")
        model = self._ensure()
        audio = np.asarray(audio, dtype=np.float32)
        segments, info = model.transcribe(
            audio,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        words: list[AsrWord] = []
        for seg in segments:
            for w in (seg.words or []):
                tok = w.word.strip()
                if not tok:
                    continue
                words.append(
                    AsrWord(
                        word=tok,
                        start=round(float(w.start), 4),
                        end=round(float(w.end), 4),
                        prob=round(float(getattr(w, "probability", 1.0) or 1.0), 4),
                    )
                )
        res = AsrResult(text="", words=words, language=self.language, model_id=self.model_info()["id"], duration=round(len(audio) / sr, 4))
        return attach_char_offsets(res)


def build_asr_backend(cfg: dict, root=None, name: str = "asr"):
    """설정 dict 로 ASR 백엔드 하나를 만든다. cfg['backend']: mock | faster_whisper."""
    cfg = cfg or {}
    backend = cfg.get("backend", "mock")
    if backend == "mock":
        return MockAsr(
            name=name,
            char_sub_rate=cfg.get("char_sub_rate", 0.035),
            char_del_rate=cfg.get("char_del_rate", 0.006),
            char_ins_rate=cfg.get("char_ins_rate", 0.005),
            word_prob_mean=cfg.get("word_prob_mean", 0.88),
            word_prob_sd=cfg.get("word_prob_sd", 0.06),
            low_conf_word_rate=cfg.get("low_conf_word_rate", 0.08),
            low_conf_drop=cfg.get("low_conf_drop", 0.25),
            time_jitter_s=cfg.get("time_jitter_s", 0.045),
            seed_salt=cfg.get("seed_salt"),
            time_jitter_outlier_rate=cfg.get("time_jitter_outlier_rate", 0.0),
            time_jitter_outlier_s=cfg.get("time_jitter_outlier_s", 0.18),
            mag_threshold=cfg.get("mag_threshold", 2.5),
        )
    if backend == "faster_whisper":
        return FasterWhisperAsr(
            model_name=cfg.get("model", "small"),
            device=cfg.get("device", "auto"),
            compute_type=cfg.get("compute_type", "int8"),
            beam_size=cfg.get("beam_size", 5),
            vad_filter=cfg.get("vad_filter", True),
            language=cfg.get("language", "ko"),
            revision=cfg.get("revision", "hf-main"),
            download_root=cfg.get("download_root"),
            name=name,
        )
    raise AsrBackendError(f"지원하지 않는 ASR 백엔드: {backend} (mock | faster_whisper)")
