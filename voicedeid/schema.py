"""자료 구조(dataclass)와 JSON 직렬화.

모든 레코드는 JSON 직렬화 가능하도록 `to_jsonable` 을 거친다.
"""
from __future__ import annotations

import dataclasses
import enum
import json
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


# ---------------------------------------------------------------------------
# 열거형
# ---------------------------------------------------------------------------
class Category(str, enum.Enum):
    """비식별 대상 정보 4분류.

    설계서(2026-12-18)는 직접 식별정보·신용정보·병력정보·간접 식별정보로 나누었으나,
    '민감정보' 는 개인정보 보호법 제23조의 법적 용어이므로 4분류 명칭을 법령 용어에 맞춰 정정했다.
    - PERSONAL_INFO  : 개인정보 (이름·전화번호·주소·직장·가족관계·희귀한 사건)      — 개인정보 보호법 제2조
    - UNIQUE_ID      : 고유식별정보 (주민등록번호)                                 — 개인정보 보호법 시행령 제19조
    - CREDIT_INFO    : 개인신용정보 (카드·계좌·보험료·보험금·환급금·소득·대출·연체) — 신용정보법 제2조 제1호의3다목
    - MEDICAL        : 병력정보 (병명·수술·투약·검사)                             — 개인정보 보호법 제23조(건강 정보)·신용정보법 제33조 제2항
    """

    PERSONAL_INFO = "personal_info"  # 개인정보
    UNIQUE_ID = "unique_id"          # 고유식별정보
    CREDIT_INFO = "credit_info"      # 개인신용정보
    MEDICAL = "medical"              # 병력정보


CATEGORY_KO: dict[Category, str] = {
    Category.PERSONAL_INFO: "개인정보",
    Category.UNIQUE_ID: "고유식별정보",
    Category.CREDIT_INFO: "개인신용정보",
    Category.MEDICAL: "병력정보",
}

CATEGORY_LEGAL_BASIS: dict[Category, str] = {
    Category.PERSONAL_INFO: "개인정보 보호법 제2조(성명·주소·전화번호 등으로 특정 개인을 알아볼 수 있는 정보)",
    Category.UNIQUE_ID: "개인정보 보호법 시행령 제19조(주민등록번호·여권번호·운전면허번호·외국인등록번호)",
    Category.CREDIT_INFO: "신용정보법 제2조 제1호의3다목(보험상품 종류·기간·보험료 등 보험계약 정보 및 보험금 청구·지급 정보)",
    Category.MEDICAL: "개인정보 보호법 제23조의 건강에 관한 정보, 신용정보법 제33조 제2항(질병·상해 정보)",
}

# 번호·금액류(부분 누출 판정 대상): 주민등록번호·전화번호·카드번호·계좌번호·보험료·보험금·소득·대출 등 금액
NUMBER_SUBTYPES = frozenset({"phone", "rrn", "card", "account", "amount", "premium", "payout"})
AMOUNT_SUBTYPES = frozenset({"amount", "premium", "payout"})


# ---------------------------------------------------------------------------
# 발화·대화
# ---------------------------------------------------------------------------
@dataclass
class SpeakerProfile:
    """화자 프로필. mock 합성음의 음색 파라미터(mock_f1/mock_f2)는 합성 전용이다."""

    speaker_id: str
    role: str                 # "agent" | "customer"
    gender: str               # "F" | "M"
    age_group: str            # "20s" ... "60s"
    voice: str                # TTS 보이스 이름 또는 mock 음색 식별자
    mock_f1: float = 0.0      # mock 합성 전용 제1 포먼트(Hz)
    mock_f2: float = 0.0      # mock 합성 전용 제2 포먼트(Hz)


@dataclass
class Turn:
    turn_id: str
    index: int
    speaker_id: str
    role: str
    text: str
    start: float = 0.0
    end: float = 0.0
    words: list[dict] = field(default_factory=list)  # TTS 단어 경계 [{text,start,end}]


@dataclass
class GoldItem:
    """정답 비식별 대상 항목. surface는 대본 원문의 정확한 부분문자열이어야 한다."""

    item_id: str
    dialogue_id: str
    category: Category
    subtype: str
    surface: str
    canonical: str
    is_number: bool
    turn_id: str
    speaker_id: str
    char_start: int
    char_end: int
    time_start: Optional[float] = None
    time_end: Optional[float] = None
    form: str = "text"  # "text" | "digits" | "spoken"


@dataclass
class Dialogue:
    dialogue_id: str
    template_id: str
    consultation_type: str
    split: str
    seed: int
    speakers: list[SpeakerProfile]
    turns: list[Turn]
    gold: list[GoldItem]
    duration: float = 0.0
    fictional: bool = True
    audio_path: Optional[str] = None  # 공개 데이터셋 원본 wav 경로(커밋하지 않음)
    source_metadata: dict = field(default_factory=dict)

    def speaker_by_role(self, role: str) -> SpeakerProfile:
        for s in self.speakers:
            if s.role == role:
                return s
        raise KeyError(role)

    def speaker(self, speaker_id: str) -> SpeakerProfile:
        for s in self.speakers:
            if s.speaker_id == speaker_id:
                return s
        raise KeyError(speaker_id)

    def turn(self, turn_id: str) -> Turn:
        for t in self.turns:
            if t.turn_id == turn_id:
                return t
        raise KeyError(turn_id)


# ---------------------------------------------------------------------------
# ASR·탐지·제거
# ---------------------------------------------------------------------------
@dataclass
class AsrWord:
    word: str
    start: float
    end: float
    prob: float = 1.0
    char_start: Optional[int] = None
    char_end: Optional[int] = None


@dataclass
class AsrResult:
    text: str
    words: list[AsrWord]
    language: str = "ko"
    model_id: str = "unknown"
    duration: float = 0.0
    meta: dict = field(default_factory=dict)


@dataclass
class DetectionSpan:
    det_id: str
    category: Category
    subtype: str
    text: str
    char_start: int
    char_end: int
    time_start: float
    time_end: float
    raw_time_start: float
    raw_time_end: float
    confidence: float
    method: str
    margin: float = 0.0
    min_word_prob: float = 1.0
    is_number: bool = False


@dataclass
class DetectionResult:
    spans: list[DetectionSpan]
    detector_id: str = "rule_lexicon_v1"
    asr_model_id: str = "unknown"
    duration: float = 0.0


@dataclass
class RedactionInterval:
    start: float
    end: float
    method: str = "silence"
    kind: str = "detection"   # "detection" | "oracle"
    normalized: bool = False
    is_number: bool = False
    source_text: str = ""
    category: str = ""


@dataclass
class RedactionResult:
    intervals: list[RedactionInterval]
    method: str = "silence"
    length_normalized: bool = False
    audio_duration: float = 0.0
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 비교 조건
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Condition:
    """짝지은 비교 조건 정의 (설계서 표 3)."""

    id: str
    voice_transform: bool
    redact: bool
    oracle: bool
    length_normalized: bool = False
    order: str = "none"  # none | vc_only | redact_only | redact_then_vc | vc_then_redact | oracle_only
    label: str = ""


PRESET_CONDITIONS: dict[str, Condition] = {
    "A": Condition("A", False, False, False, False, "none", "원본 (기준선)"),
    "B": Condition("B", True, False, False, False, "vc_only", "목소리 변환만"),
    "C": Condition("C", False, True, False, False, "redact_only", "대상 구간 제거만"),
    "D1": Condition("D1", True, True, False, False, "redact_then_vc", "제거 후 변환 (제안 방식)"),
    "D2": Condition("D2", True, True, False, False, "vc_then_redact", "변환 후 제거 (순서 비교)"),
    "S": Condition("S", False, True, True, False, "oracle_only", "오라클 제거 (정답 구간)"),
    # 길이 정규화 변형: 번호류 제거 구간을 균일 길이로 맞춘다
    "D1_LN": Condition("D1_LN", True, True, False, True, "redact_then_vc", "제거(길이 정규화) 후 변환"),
    "D2_LN": Condition("D2_LN", True, True, False, True, "vc_then_redact", "변환 후 제거(길이 정규화)"),
    "S_LN": Condition("S_LN", False, True, True, True, "oracle_only", "오라클 제거 (길이 정규화)"),
}


def get_condition(cond_id: str) -> Condition:
    if cond_id not in PRESET_CONDITIONS:
        raise KeyError(f"알 수 없는 조건: {cond_id} (가능: {sorted(PRESET_CONDITIONS)})")
    return PRESET_CONDITIONS[cond_id]


# ---------------------------------------------------------------------------
# 실행 기록
# ---------------------------------------------------------------------------
@dataclass
class LeakJudgment:
    item_id: str
    category: str
    subtype: str
    is_number: bool
    leak_type: str        # "none" | "full" | "partial"
    restored_digits: str = ""
    matched_len: int = 0
    gold_digits_len: int = 0
    local_hyp_text: str = ""
    cause: Optional[str] = None  # E1: asr_error | detection_miss | time_alignment_error | other


@dataclass
class RunRecord:
    dialogue_id: str
    condition: str
    template_id: str
    consultation_type: str
    split: str
    speakers: list[str] = field(default_factory=list)
    n_gold: int = 0
    n_leak_full: int = 0
    n_leak_partial: int = 0
    r1_matched: int = 0
    detections: int = 0
    e1_causes: dict = field(default_factory=dict)
    over_redaction_s: float = 0.0
    non_target_s: float = 0.0
    o1: float = 0.0
    cer_errors: int = 0
    cer_ref_len: int = 0
    u1: float = 0.0
    u2_pred: Optional[str] = None
    u2_true: Optional[str] = None
    duration: float = 0.0
    leaks: list = field(default_factory=list)
    intervals: list = field(default_factory=list)
    detection_spans: list = field(default_factory=list)
    gold_spans: list = field(default_factory=list)
    pipeline_asr_text: Optional[str] = None
    eval_asr_text: Optional[str] = None
    error: Optional[str] = None
    retries: int = 0
    timings_s: dict = field(default_factory=dict)
    llm_stats: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# JSON 직렬화 도우미
# ---------------------------------------------------------------------------
def to_jsonable(obj: Any) -> Any:
    """dataclass·Enum·numpy 값을 JSON 직렬화 가능한 기본형으로 바꾼다."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if hasattr(obj, "value") and isinstance(obj, enum.Enum):  # pragma: no cover
        return obj.value
    return obj


def dumps(obj: Any, *, indent: Optional[int] = None, sort_keys: bool = False) -> str:
    return json.dumps(to_jsonable(obj), ensure_ascii=False, indent=indent, sort_keys=sort_keys)


def canonical_json(obj: Any) -> str:
    """해시용 정규화 JSON (키 정렬, 공백 없음)."""
    return json.dumps(to_jsonable(obj), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
