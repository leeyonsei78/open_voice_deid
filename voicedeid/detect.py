"""비식별 대상 구간 탐지.

구성
----
1. 규칙(번호·금액류) : 주민등록번호·전화번호·카드번호·계좌번호, 금액(보험료·보험금·환급금·소득·대출·연체…), 주소, 이름(문맥)
   - 음성 전사 형태("공일공에 일이삼사…", "삼백오십만 원")와 숫자 형태("010-1234-5678", "350만원", "12만 3천 원") 모두 탐지한다.
2. 사전/패턴         : 병력(병명·수술·약물·검사), 개인신용(대출·연체·카드값·소득·신용등급·보험료·보험금),
                       개인정보(직장·가족관계·희귀한 사건) 표현 + 문맥 트리거
3. 선택적 LLM        : Ollama(qwen2.5:14b 등) 인터페이스. 기본 비활성.
4. 시간 매핑          : ASR 단어 타임스탬프 ↔ 전사문 문자 스팬 정렬로 시간 구간 산출.
                       단어 인식 신뢰도(prob)가 낮으면 여유 시간(margin)을 넓힌다.

출력: DetectionResult(spans=[DetectionSpan(time_start,time_end, category, confidence, ...)])
4분류: 개인정보(PERSONAL_INFO) · 고유식별정보(UNIQUE_ID) · 개인신용정보(CREDIT_INFO) · 병력정보(MEDICAL)
"""
from __future__ import annotations

import hashlib
import json
import re
import socket
import time
import urllib.error
import urllib.request
import traceback
from dataclasses import dataclass
from typing import Callable

from .ko_text import extract_digit_runs, iter_amount_matches
from .schema import (
    AsrResult,
    AsrWord,
    Category,
    DetectionResult,
    DetectionSpan,
)


class DetectorBackendError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# 사전
# ---------------------------------------------------------------------------
CREDIT_TERMS: dict[str, str] = {
    "약관대출": "loan",
    "신용대출": "loan",
    "담보대출": "loan",
    "전세자금대출": "loan",
    "카드값": "card_debt",
    "연체": "delinquency",
    "연체료": "delinquency",
    "신용등급": "credit_rating",
    "신용점수": "credit_rating",
    "월급": "income",
    "연봉": "income",
    "원리금": "repayment",
    "할부금": "repayment",
    "분할상환": "repayment",
}

MEDICAL_TERMS: dict[str, str] = {}
for _t in [
    "갑상선암", "위암", "대장암", "유방암", "폐암", "간암", "당뇨병", "고혈압", "고지혈증",
    "협심증", "심근경색", "뇌졸중", "천식", "우울증", "공황장애", "디스크", "관절염", "백내장",
    "녹내장", "전립선비대증", "신부전", "간경화", "아토피", "역류성식도염", "빈혈",
    "갑상선기능저하증", "치매", "파킨슨병",
]:
    MEDICAL_TERMS[_t] = "disease"
for _t in ["수술", "절제술", "항암치료", "방사선치료", "스텐트삽입"]:
    MEDICAL_TERMS[_t] = "surgery"
for _t in ["메트포르민", "혈압약", "인슐린", "스타틴", "아스피린", "진통제", "항우울제", "수면제", "혈전용해제"]:
    MEDICAL_TERMS[_t] = "medication"
for _t in ["MRI", "CT", "내시경", "조직검사", "혈액검사", "초음파", "심전도", "투석"]:
    MEDICAL_TERMS[_t] = "test"

INDIRECT_TERMS: dict[str, str] = {}
for _t in ["교장", "교감", "교사", "간호사", "공무원", "경찰관", "소방관", "자영업", "회사원", "은행원", "약사", "군인"]:
    INDIRECT_TERMS[_t] = "workplace"
for _t in ["시어머니", "장인어른", "계부", "계모", "이혼", "별거", "사별", "양육권", "친권"]:
    INDIRECT_TERMS[_t] = "family"
for _t in ["교통사고", "산재", "파산", "개인회생", "이민", "입양"]:
    INDIRECT_TERMS[_t] = "rare_event"
# 직장·가족관계·희귀한 사건은 개인정보(PERSONAL_INFO) 하위 유형로 둔다.
PERSONAL_CONTEXT_TERMS = INDIRECT_TERMS

# 문맥 트리거가 같은 문장(±window 글자) 안에 있어야 탐지하는 약한 표현
WEAK_TERMS: dict[str, tuple[Category, str, tuple[str, ...]]] = {
    "이자": (Category.CREDIT_INFO, "interest", ("대출", "상환", "갚", "원금", "금리", "이율")),
}

# 금액 문맥 트리거 — 가장 가까운 트리거로 하위 유형을 정한다.
PREMIUM_TRIGGERS = ("보험료", "납입")
PAYOUT_TRIGGERS = ("보험금", "해지환급금", "환급금", "청구액", "수령액", "지급액", "보장금액")
CREDIT_AMOUNT_TRIGGERS = ("월급", "연봉", "소득", "급여", "수입", "벌고", "받고", "대출", "연체", "갚")
_AMOUNT_TRIGGER_GROUPS: dict[str, tuple[str, ...]] = {
    "premium": PREMIUM_TRIGGERS,
    "payout": PAYOUT_TRIGGERS,
    "credit": CREDIT_AMOUNT_TRIGGERS,
}

# 정규식
RE_ADDRESS = re.compile(r"(?:[가-힣]+(?:시|도|구|군)\s+)?[가-힣]+(?:대로|로|길)\s*\d+(?:-\d+)?")
RE_NAME = re.compile(r"(?:성함|이름)(?:은|이)?\s*([가-힣]{2,4})(?=입니다|이에요|예요|이고|이라고|님)")

# 하위 유형 → 4분류
_CATEGORY_BY_SUBTYPE: dict[str, Category] = {
    "name": Category.PERSONAL_INFO, "phone": Category.PERSONAL_INFO, "address": Category.PERSONAL_INFO,
    "workplace": Category.PERSONAL_INFO, "family": Category.PERSONAL_INFO, "rare_event": Category.PERSONAL_INFO,
    "rrn": Category.UNIQUE_ID,
    "card": Category.CREDIT_INFO, "account": Category.CREDIT_INFO, "amount": Category.CREDIT_INFO,
    "premium": Category.CREDIT_INFO, "payout": Category.CREDIT_INFO,
}


@dataclass
class DetectionConfig:
    base_margin_s: float = 0.12
    low_conf_threshold: float = 0.6
    low_conf_extra_margin_s: float = 0.08
    min_digits: int = 8
    trigger_window_chars: int = 30


def _classify_number_run(digits: str) -> tuple[Category, str]:
    n = len(digits)
    if n == 16:
        return Category.CREDIT_INFO, "card"
    if n == 13:
        return Category.UNIQUE_ID, "rrn"
    if digits.startswith("01") and n in (10, 11):
        return Category.PERSONAL_INFO, "phone"
    return Category.CREDIT_INFO, "account"


def _has_any(text: str, start: int, end: int, words: tuple[str, ...], window: int) -> bool:
    lo = max(0, start - window)
    hi = min(len(text), end + window)
    seg = text[lo:hi]
    return any(w in seg for w in words)


def _find_terms(text: str, terms: dict[str, str], category: Category, method: str, conf: float,
                trigger_window: int = 30) -> list[dict]:
    """긴 용어 우선으로 겹치지 않게 사전 용어를 찾는다."""
    ordered = sorted(terms.items(), key=lambda kv: -len(kv[0]))
    taken: list[tuple[int, int]] = []
    out: list[dict] = []
    for term, subtype in ordered:
        start = 0
        while True:
            i = text.find(term, start)
            if i < 0:
                break
            j = i + len(term)
            start = j
            if any(not (j <= a or i >= b) for a, b in taken):
                continue  # 이미 긴 용어로 잡힌 부분과 겹침
            taken.append((i, j))
            out.append({
                "char_start": i, "char_end": j, "category": category, "subtype": subtype,
                "confidence": conf, "method": method, "is_number": False, "text": text[i:j],
            })
    return out


def _word_overlaps(words: list[AsrWord], cs: int, ce: int) -> list[AsrWord]:
    out = []
    for w in words:
        if w.char_start is None or w.char_end is None:
            continue
        if w.char_end > cs and w.char_start < ce:
            out.append(w)
    return out


def _nearest_trigger_group(text: str, start: int, end: int, window: int) -> tuple[str | None, float | None]:
    """금액 구간 주변에서 가장 가까운 트리거 묶음('premium'|'payout'|'credit')을 찾는다."""
    lo = max(0, start - window)
    hi = min(len(text), end + window)
    best_group: str | None = None
    best_dist: float | None = None
    for group, kws in _AMOUNT_TRIGGER_GROUPS.items():
        for kw in kws:
            pos = text.find(kw, lo, hi)
            while pos >= 0:
                kend = pos + len(kw)
                if pos < end and kend > start:
                    dist = 0
                else:
                    dist = min(abs(start - kend), abs(pos - end))
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_group = group
                pos = text.find(kw, pos + 1, hi)
    return best_group, best_dist


class DeidTargetDetector:
    """규칙 + 사전(+선택적 LLM) 기반 비식별 대상 구간 탐지기."""

    def __init__(self, cfg: dict | None = None) -> None:
        cfg = cfg or {}
        self.cfg = DetectionConfig(
            base_margin_s=cfg.get("base_margin_s", 0.12),
            low_conf_threshold=cfg.get("low_conf_threshold", 0.6),
            low_conf_extra_margin_s=cfg.get("low_conf_extra_margin_s", 0.08),
            min_digits=cfg.get("min_digits", 8),
            trigger_window_chars=cfg.get("trigger_window_chars", 30),
        )
        llm_cfg = cfg.get("llm") or {}
        self.llm = OllamaDetector(
            **{
                k: llm_cfg[k]
                for k in (
                    "model", "host", "think", "num_ctx", "num_predict",
                    "draft_num_predict", "temperature", "top_p", "seed",
                    "keep_alive", "timeout_s",
                )
                if k in llm_cfg
            }
        ) if llm_cfg.get("enabled") else None
        self.detector_id = "rule_lexicon_v1" + ("+ollama" if self.llm is not None else "")
        self._failures: list[dict] = []

    def model_info(self) -> dict:
        info = {"id": self.detector_id, "revision": "1", "weights_sha256": None, "backend": "rule_lexicon"}
        if self.llm is not None:
            info["llm"] = self.llm.model_info()
        return info

    # ---- 후보 문자 스팬 찾기 ----
    def _candidates(self, text: str) -> list[dict]:
        cfg = self.cfg
        cands: list[dict] = []

        # 1) 번호류 (규칙)
        for run in extract_digit_runs(text, min_digits=cfg.min_digits):
            cat, subtype = _classify_number_run(run.digits)
            cands.append({
                "char_start": run.start, "char_end": run.end, "category": cat, "subtype": subtype,
                "confidence": 0.98, "method": "rule_number", "is_number": True, "text": text[run.start:run.end],
            })

        # 2) 주소
        for m in RE_ADDRESS.finditer(text):
            cands.append({
                "char_start": m.start(), "char_end": m.end(), "category": Category.PERSONAL_INFO, "subtype": "address",
                "confidence": 0.85, "method": "rule_address", "is_number": False, "text": m.group(0),
            })

        # 3) 금액 (보험료·보험금·환급금·소득·대출… / 숫자형·한국어 수사형 금액 모두)
        for am in iter_amount_matches(text):
            group, _dist = _nearest_trigger_group(text, am.start, am.end, cfg.trigger_window_chars)
            if group == "premium":
                subtype, conf = "premium", 0.97
            elif group == "payout":
                subtype, conf = "payout", 0.97
            elif group == "credit":
                subtype, conf = "amount", 0.95
            else:
                subtype, conf = "amount", 0.72  # 문맥 트리거 없는 단독 금액
            cands.append({
                "char_start": am.start, "char_end": am.end, "category": Category.CREDIT_INFO, "subtype": subtype,
                "confidence": conf, "method": "rule_amount", "is_number": True, "text": am.text,
            })

        # 4) 이름 (문맥 패턴)
        for m in RE_NAME.finditer(text):
            cands.append({
                "char_start": m.start(1), "char_end": m.end(1), "category": Category.PERSONAL_INFO, "subtype": "name",
                "confidence": 0.82, "method": "rule_name", "is_number": False, "text": m.group(1),
            })

        # 5) 사전 용어 (강한 용어)
        cands += _find_terms(text, CREDIT_TERMS, Category.CREDIT_INFO, "lexicon_credit", 0.9, cfg.trigger_window_chars)
        cands += _find_terms(text, MEDICAL_TERMS, Category.MEDICAL, "lexicon_medical", 0.9, cfg.trigger_window_chars)
        cands += _find_terms(text, PERSONAL_CONTEXT_TERMS, Category.PERSONAL_INFO, "lexicon_personal", 0.9, cfg.trigger_window_chars)

        # 6) 약한 용어 (문맥 트리거 필요)
        for term, (cat, subtype, triggers) in WEAK_TERMS.items():
            start = 0
            while True:
                i = text.find(term, start)
                if i < 0:
                    break
                start = i + len(term)
                if _has_any(text, i, i + len(term), triggers, cfg.trigger_window_chars):
                    cands.append({
                        "char_start": i, "char_end": i + len(term), "category": cat, "subtype": subtype,
                        "confidence": 0.72, "method": "lexicon_weak", "is_number": False, "text": term,
                    })

        # 겹침 제거: 긴 스팬 우선(같은 길이면 앞쪽)
        cands.sort(key=lambda c: (c["char_start"], -(c["char_end"] - c["char_start"]), -c["confidence"]))
        kept: list[dict] = []
        for c in cands:
            if any(not (c["char_end"] <= k["char_start"] or c["char_start"] >= k["char_end"]) for k in kept):
                continue
            kept.append(c)
        return kept

    def _finalize(self, asr: AsrResult, candidates: list[dict], duration: float) -> DetectionResult:
        cfg = self.cfg
        spans: list[DetectionSpan] = []
        for ci, c in enumerate(sorted(candidates, key=lambda x: x["char_start"])):
            ws = _word_overlaps(asr.words, c["char_start"], c["char_end"])
            if not ws:
                continue
            raw_start = min(w.start for w in ws)
            raw_end = max(w.end for w in ws)
            min_prob = min(w.prob for w in ws)
            margin = cfg.base_margin_s + (cfg.low_conf_extra_margin_s if min_prob < cfg.low_conf_threshold else 0.0)
            t0 = max(0.0, raw_start - margin)
            t1 = raw_end + margin
            if duration > 0:
                t1 = min(t1, duration)
            conf = round(float(c["confidence"]) * min(1.0, float(min_prob) / 0.8 + 0.2), 4)
            spans.append(
                DetectionSpan(
                    det_id=f"d{ci:03d}",
                    category=c["category"],
                    subtype=c["subtype"],
                    text=c["text"],
                    char_start=c["char_start"],
                    char_end=c["char_end"],
                    time_start=round(t0, 4),
                    time_end=round(t1, 4),
                    raw_time_start=round(raw_start, 4),
                    raw_time_end=round(raw_end, 4),
                    confidence=conf,
                    method=c["method"],
                    margin=round(margin, 4),
                    min_word_prob=round(float(min_prob), 4),
                    is_number=bool(c["is_number"]),
                )
            )
        spans.sort(key=lambda s: (s.time_start, s.time_end))
        return DetectionResult(
            spans=spans,
            detector_id=self.detector_id,
            asr_model_id=asr.model_id,
            duration=duration,
        )

    def detect(self, asr: AsrResult, duration: float | None = None) -> DetectionResult:
        if duration is None:
            duration = asr.duration or (max((w.end for w in asr.words), default=0.0))
        cands = self._candidates(asr.text)
        if self.llm is not None:
            try:
                cands += self.llm.llm_candidates(asr)
            except DetectorBackendError as e:
                # LLM은 보강기이므로 연결·응답 오류가 규칙 탐지를 막지 않는다.
                self._failures.append({
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(limit=3),
                })
            cands = _merge_candidates(cands)
        return self._finalize(asr, cands, duration)

    def pop_failures(self) -> list[dict]:
        failures = list(self._failures)
        self._failures.clear()
        return failures

    def pop_llm_stats(self) -> list[dict]:
        """탐지기 내부 LLM 호출 telemetry를 소비한다."""
        if self.llm is None:
            return []
        pop = getattr(self.llm, "pop_call_stats", None)
        return list(pop()) if callable(pop) else []


def _merge_candidates(cands: list[dict]) -> list[dict]:
    """겹치는 후보는 긴 스팬, 같은 길이면 높은 confidence 우선으로 병합한다."""
    ordered = sorted(
        cands,
        key=lambda c: (
            -(int(c["char_end"]) - int(c["char_start"])),
            -float(c.get("confidence", 0.0)),
            int(c["char_start"]),
        ),
    )
    kept: list[dict] = []
    for candidate in ordered:
        if any(
            not (
                candidate["char_end"] <= existing["char_start"]
                or candidate["char_start"] >= existing["char_end"]
            )
            for existing in kept
        ):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda c: (c["char_start"], c["char_end"]))


# ---------------------------------------------------------------------------
# 선택적 LLM 탐지기 (Ollama, 집 PC qwen2.5:14b 용) — 기본 비활성
# ---------------------------------------------------------------------------
_LLM_PROMPT = """너는 보험 상담 전사문에서 비식별 대상 정보(개인정보·고유식별정보·개인신용정보·병력정보) 구간을 찾는 탐지기다.
아래 전사문에서 해당하는 표현을 모두 찾아 반드시 JSON 객체로만 답하라.
형식은 {{"items":[{{"text":"<전사문의 정확한 부분문자열>","category":"personal_info|unique_id|credit_info|medical"}}]}} 이다.
찾을 대상이 없으면 반드시 {{"items":[]}}라고 답하라. 설명이나 다른 글자는 쓰지 마라.

예시:
전사문: "성함은 홍길동이고 연락처는 010-1234-5678이며 당뇨병 진단을 받았습니다."
응답: {{"items":[
  {{"text":"홍길동","category":"personal_info"}},
  {{"text":"010-1234-5678","category":"personal_info"}},
  {{"text":"당뇨병","category":"medical"}}
]}}

전사문:
{text}
"""

_LLM_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": ["personal_info", "unique_id", "credit_info", "medical"],
                    },
                },
                "required": ["text", "category"],
            },
        },
    },
    "required": ["items"],
}

_CAT_FROM_STR = {
    "personal_info": Category.PERSONAL_INFO,
    "personal": Category.PERSONAL_INFO,
    "unique_id": Category.UNIQUE_ID,
    "unique": Category.UNIQUE_ID,
    "credit_info": Category.CREDIT_INFO,
    "credit": Category.CREDIT_INFO,
    "medical": Category.MEDICAL,
}


def _find_candidate_spans(text: str, candidate: str) -> list[tuple[int, int]]:
    """정확히 찾고, 실패하면 공백을 제거한 문자열로 한 번 더 찾는다."""
    found: list[tuple[int, int]] = []
    start = 0
    while True:
        index = text.find(candidate, start)
        if index < 0:
            break
        found.append((index, index + len(candidate)))
        start = index + len(candidate)
    if found:
        return found

    compact_text: list[str] = []
    text_positions: list[int] = []
    for index, char in enumerate(text):
        if not char.isspace():
            compact_text.append(char)
            text_positions.append(index)
    compact_candidate = "".join(char for char in candidate if not char.isspace())
    if not compact_candidate:
        return []
    compact = "".join(compact_text)
    start = 0
    while True:
        index = compact.find(compact_candidate, start)
        if index < 0:
            break
        end_index = index + len(compact_candidate) - 1
        found.append((text_positions[index], text_positions[end_index] + 1))
        start = index + len(compact_candidate)
    return found


class OllamaDetector:
    """Ollama 로컬 LLM 탐지기 인터페이스 (기본 비활성)."""

    def __init__(
        self,
        model: str = "qwen2.5:14b",
        host: str = "http://localhost:11434",
        think: bool = False,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        draft_num_predict: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        keep_alive: int | float | str | None = None,
        timeout_s: int = 60,
        http_post: Callable[[str, bytes, float], bytes] | None = None,
        http_get: Callable[[str, float], bytes] | None = None,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.think = bool(think)
        self.num_ctx = int(num_ctx) if num_ctx is not None else None
        self.num_predict = int(num_predict) if num_predict is not None else None
        self.draft_num_predict = (
            int(draft_num_predict) if draft_num_predict is not None else None
        )
        self.temperature = float(temperature) if temperature is not None else None
        self.top_p = float(top_p) if top_p is not None else None
        self.seed = int(seed) if seed is not None else None
        self.keep_alive = keep_alive
        self.timeout_s = timeout_s
        self.http_post = http_post
        self.http_get = http_get
        self._call_stats: list[dict] = []
        self._model_metadata: dict | None = None
        self._model_metadata_loaded = False

    def model_info(self) -> dict:
        info = {
            "id": f"ollama:{self.model}",
            "revision": "local",
            "weights_sha256": None,
            "backend": "ollama",
            "think": self.think,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "draft_num_predict": self.draft_num_predict,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
            "keep_alive": self.keep_alive,
            "timeout_s": self.timeout_s,
        }
        metadata = self._fetch_model_metadata()
        info.update({
            "digest": metadata.get("digest"),
            "parameter_size": metadata.get("parameter_size"),
            "quantization_level": metadata.get("quantization_level"),
            "metadata_source": metadata.get("source"),
            "metadata_error": metadata.get("error"),
        })
        return info

    def _post_json(self, url: str, payload: dict, timeout_s: float) -> dict:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if self.http_post is not None:
            raw = self.http_post(url, body, timeout_s)
        else:
            request = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                raw = response.read()
        decoded = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        value = json.loads(decoded)
        if not isinstance(value, dict):
            raise ValueError("Ollama metadata 응답이 JSON object가 아닙니다")
        return value

    def _get_json(self, url: str, timeout_s: float) -> dict:
        if self.http_get is not None:
            raw = self.http_get(url, timeout_s)
        else:
            request = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                raw = response.read()
        decoded = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        value = json.loads(decoded)
        if not isinstance(value, dict):
            raise ValueError("Ollama tags 응답이 JSON object가 아닙니다")
        return value

    def _fetch_model_metadata(self) -> dict:
        if self._model_metadata_loaded:
            return dict(self._model_metadata or {})
        self._model_metadata_loaded = True
        timeout_s = min(5.0, max(1.0, float(self.timeout_s)))
        errors: list[str] = []
        show: dict | None = None
        tags: dict | None = None
        try:
            show = self._post_json(
                f"{self.host}/api/show", {"name": self.model}, timeout_s,
            )
        except Exception as exc:
            errors.append(f"/api/show {type(exc).__name__}: {exc}")
        try:
            if show is None or not show.get("digest"):
                tags = self._get_json(f"{self.host}/api/tags", timeout_s)
        except Exception as exc:
            errors.append(f"/api/tags {type(exc).__name__}: {exc}")

        details: dict = {}
        digest = None
        source = None
        if isinstance(show, dict):
            details = show.get("details") if isinstance(show.get("details"), dict) else {}
            digest = show.get("digest")
            source = "/api/show"
        if isinstance(tags, dict):
            models = tags.get("models")
            if isinstance(models, list):
                match = next(
                    (
                        item for item in models
                        if isinstance(item, dict)
                        and (item.get("name") == self.model or item.get("model") == self.model)
                    ),
                    None,
                )
                if isinstance(match, dict):
                    tag_details = match.get("details")
                    if isinstance(tag_details, dict):
                        details = {**details, **tag_details}
                    digest = digest or match.get("digest")
                    source = source or "/api/tags"
                elif show is None:
                    errors.append(f"/api/tags에서 model={self.model}을 찾지 못함")

        metadata = {
            "digest": digest,
            "parameter_size": details.get("parameter_size"),
            "quantization_level": details.get("quantization_level"),
            "source": source,
            "error": None,
        }
        missing = [
            name for name in ("digest", "parameter_size", "quantization_level")
            if not metadata.get(name)
        ]
        if missing:
            reason = "; ".join(errors) if errors else "응답에 필요한 필드가 없음"
            metadata["error"] = f"{reason}; missing={','.join(missing)}"
        self._model_metadata = metadata
        return dict(metadata)

    def _request_options(self) -> dict:
        options = {}
        for name, value in (
            ("num_ctx", self.num_ctx),
            ("num_predict", self.num_predict),
            ("draft_num_predict", self.draft_num_predict),
            ("temperature", self.temperature),
            ("top_p", self.top_p),
            ("seed", self.seed),
        ):
            if value is not None:
                options[name] = value
        return options

    def request_spec(self) -> dict:
        """실제 /api/generate 요청에서 고정되는 필드를 그대로 반환한다."""
        spec = {
            "endpoint": f"{self.host}/api/generate",
            "model": self.model,
            "stream": False,
            # Qwen4의 thinking 제어용 Ollama API 필드는 think이다.
            "think": self.think,
            "options": self._request_options(),
            "format": _LLM_RESPONSE_SCHEMA,
        }
        if self.keep_alive is not None:
            spec["keep_alive"] = self.keep_alive
        return spec

    def pop_call_stats(self) -> list[dict]:
        stats = list(self._call_stats)
        self._call_stats.clear()
        return stats

    def llm_candidates(self, asr: AsrResult) -> list[dict]:
        started = time.perf_counter()
        stat = {
            "failure": False,
            "failure_reason": None,
            "response_preview": "",
            "empty_kind": None,
            "located_candidates": 0,
            "empty_response": False,
            "unlocated_candidates": 0,
            "request_sha256": None,
            "response_sha256": None,
            "request_options": self._request_options(),
            "request_format": _LLM_RESPONSE_SCHEMA,
            "request_think": self.think,
            "request_keep_alive": self.keep_alive,
            "timed_out": False,
            "thinking_response": False,
            "input_tokens": None,
            "prompt_eval_duration_s": None,
            "eval_tokens": None,
            "eval_duration_s": None,
            "total_duration_s": None,
        }
        prompt = _LLM_PROMPT.format(text=asr.text)
        try:
            request_body = {
                key: value for key, value in self.request_spec().items()
                if key != "endpoint"
            }
            request_body["prompt"] = prompt
            body = json.dumps(request_body, ensure_ascii=False).encode("utf-8")
            stat["request_sha256"] = hashlib.sha256(body).hexdigest()
            try:
                if self.http_post is not None:
                    raw_response = self.http_post(f"{self.host}/api/generate", body, self.timeout_s)
                    raw_bytes = (
                        raw_response.encode("utf-8")
                        if isinstance(raw_response, str) else raw_response
                    )
                    stat["response_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
                    payload = json.loads(
                        raw_response.decode("utf-8") if isinstance(raw_response, bytes) else raw_response
                    )
                else:
                    req = urllib.request.Request(
                        f"{self.host}/api/generate", data=body,
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                        raw_response = resp.read()
                        stat["response_sha256"] = hashlib.sha256(raw_response).hexdigest()
                        payload = json.loads(raw_response.decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                reason = getattr(e, "reason", None)
                stat["timed_out"] = bool(
                    isinstance(e, (TimeoutError, socket.timeout))
                    or isinstance(reason, (TimeoutError, socket.timeout))
                    or "timed out" in str(e).lower()
                )
                raise DetectorBackendError(
                    f"Ollama 호출 실패 ({self.host}, model={self.model}): {e}"
                ) from e
            if not isinstance(payload, dict):
                raise DetectorBackendError("Ollama 응답이 JSON object가 아닙니다")
            response_text = payload.get("response", "")
            stat["input_tokens"] = payload.get("prompt_eval_count")
            prompt_eval_ns = payload.get("prompt_eval_duration")
            eval_ns = payload.get("eval_duration")
            total_ns = payload.get("total_duration")
            if prompt_eval_ns is not None:
                stat["prompt_eval_duration_s"] = round(float(prompt_eval_ns) / 1e9, 6)
            if eval_ns is not None:
                stat["eval_duration_s"] = round(float(eval_ns) / 1e9, 6)
            if total_ns is not None:
                stat["total_duration_s"] = round(float(total_ns) / 1e9, 6)
            stat["eval_tokens"] = payload.get("eval_count")
            thinking = payload.get("thinking")
            stat["thinking_response"] = bool(
                (isinstance(thinking, str) and thinking.strip())
                or (
                    isinstance(response_text, str)
                    and bool(re.search(r"<(?:think|thinking)>", response_text, re.IGNORECASE))
                )
            )
            if isinstance(response_text, str):
                stat["response_preview"] = response_text[:500]
            if not isinstance(response_text, str) or not response_text.strip():
                stat["empty_kind"] = "response_empty"
                return []
            try:
                raw = json.loads(response_text)
            except Exception as e:
                raise DetectorBackendError(f"Ollama 응답 JSON 파싱 실패: {e}") from e
            if isinstance(raw, dict):
                raw = raw.get("items", raw.get("spans", []))
            out: list[dict] = []
            valid_items = 0
            if isinstance(raw, list) and not raw:
                stat["empty_kind"] = "items_empty"
            for it in raw if isinstance(raw, list) else []:
                if not isinstance(it, dict):
                    continue
                txt = str(it.get("text", "")).strip()
                cat = _CAT_FROM_STR.get(str(it.get("category", "")).strip().lower())
                if not txt or cat is None:
                    continue
                valid_items += 1
                spans = _find_candidate_spans(asr.text, txt)
                if not spans:
                    stat["unlocated_candidates"] += 1
                    continue
                for char_start, char_end in spans:
                    out.append({
                        "char_start": char_start, "char_end": char_end, "category": cat, "subtype": "llm",
                        "confidence": 0.7, "method": "ollama_llm", "is_number": False, "text": txt,
                    })
                stat["located_candidates"] += len(spans)
            if isinstance(raw, list) and valid_items == 0:
                stat["empty_kind"] = "items_empty"
            return out
        except DetectorBackendError as e:
            stat["failure"] = True
            stat["failure_reason"] = f"{type(e).__name__}: {e}"
            raise
        except Exception as e:
            stat["failure"] = True
            stat["failure_reason"] = f"{type(e).__name__}: {e}"
            raise DetectorBackendError(f"Ollama 응답 처리 실패: {e}") from e
        finally:
            stat["duration_s"] = round(time.perf_counter() - started, 6)
            self._call_stats.append(stat)
