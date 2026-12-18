"""짝지은 비교 조건 실행기 (설계서 표 3).

A  : 원본 (아무 처리 없음)
B  : 목소리 변환만 (VC)
C  : 비식별 대상 구간 제거만 (ASR → 탐지 → 제거)
D1 : 제거 후 변환 (원본에서 ASR → 탐지 → 제거 → VC)
D2 : 변환 후 제거 (먼저 VC → **변환된 오디오에서 다시 ASR → 탐지** → 제거)
S  : 오라클 제거 (정답 구간을 그대로 제거)

+ length_normalized 변형(D1_LN, D2_LN, S_LN): 번호류 제거 구간을 균일 길이로 맞춘다.

D2 는 변환이 ASR·탐지 품질과 경계에 주는 순서 효과를 재려는 것이므로,
변환 후 오디오에 대해 ASR·탐지를 새로 돌린다(원본 탐지 결과를 재사용하지 않는다).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from .redact import redact_audio
from .schema import (
    AsrResult,
    Condition,
    DetectionResult,
    DetectionSpan,
    Dialogue,
    RedactionInterval,
    RedactionResult,
    get_condition,
)


@dataclass
class Services:
    pipeline_asr: object          # .transcribe(audio, sr) -> AsrResult
    detector: object              # .detect(asr, duration=...) -> DetectionResult
    anonymizer: object            # .process(audio, sr, rng=..., segment_bounds=...) -> np.ndarray
    redaction_method: str = "silence"
    length_norm: dict = field(default_factory=lambda: {"enabled": True, "duration_s": 1.2})
    base_seed: int = 0
    vc_segment_by_turn: bool = True


@dataclass
class ConditionOutput:
    condition: Condition
    audio: np.ndarray
    pipeline_asr: AsrResult | None = None
    detection: DetectionResult | None = None
    redaction: RedactionResult | None = None
    call_log: list[str] = field(default_factory=list)


def _interval_seed(base_seed: int, dialogue_id: str, condition_id: str) -> int:
    h = hashlib.sha256(f"{base_seed}|{dialogue_id}|{condition_id}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % (2**32 - 1)


def detection_to_intervals(det: DetectionResult | None) -> list[RedactionInterval]:
    if det is None:
        return []
    return [
        RedactionInterval(
            start=s.time_start, end=s.time_end, kind="detection", normalized=False,
            is_number=s.is_number, source_text=s.text, category=s.category.value,
        )
        for s in det.spans
    ]


def oracle_intervals(dialogue: Dialogue) -> list[RedactionInterval]:
    out: list[RedactionInterval] = []
    for g in dialogue.gold:
        if g.time_start is None or g.time_end is None:
            continue
        out.append(
            RedactionInterval(
                start=g.time_start, end=g.time_end, kind="oracle", normalized=False,
                is_number=g.is_number, source_text=g.surface, category=g.category.value,
            )
        )
    return out


def run_condition(
    dialogue: Dialogue,
    audio_in: np.ndarray,
    sr: int,
    condition: str | Condition,
    services: Services,
) -> ConditionOutput:
    """한 대화에 한 조건을 적용한다. 함수 경계(step_vc/step_asr/step_detect/step_redact)가 분명하다."""
    cond = get_condition(condition) if isinstance(condition, str) else condition
    log: list[str] = []
    audio = np.array(audio_in, dtype=np.float32, copy=True)
    duration = len(audio) / sr
    asr: AsrResult | None = None
    det: DetectionResult | None = None
    red: RedactionResult | None = None
    seed = _interval_seed(services.base_seed, dialogue.dialogue_id, cond.id)
    rng = np.random.default_rng(seed)
    seg_bounds = [(t.start, t.end) for t in dialogue.turns] if services.vc_segment_by_turn else None
    ln = services.length_norm if cond.length_normalized else None

    def step_vc(a: np.ndarray) -> np.ndarray:
        log.append("vc")
        return np.asarray(
            services.anonymizer.process(a, sr, rng=rng, segment_bounds=seg_bounds), dtype=np.float32
        )

    def step_asr(a: np.ndarray) -> AsrResult:
        log.append("asr")
        return services.pipeline_asr.transcribe(a, sr)

    def step_detect(asr_res: AsrResult, dur: float) -> DetectionResult:
        log.append("detect")
        return services.detector.detect(asr_res, duration=dur)

    def step_redact(a: np.ndarray, intervals: list[RedactionInterval]) -> tuple[np.ndarray, RedactionResult]:
        log.append("redact")
        return redact_audio(
            a, sr, intervals, method=services.redaction_method,
            length_normalization=ln, seed=seed,
        )

    order = cond.order
    if order == "none":
        pass
    elif order == "vc_only":
        audio = step_vc(audio)
    elif order == "redact_only":
        asr = step_asr(audio)
        det = step_detect(asr, duration)
        audio, red = step_redact(audio, detection_to_intervals(det))
    elif order == "oracle_only":
        audio, red = step_redact(audio, oracle_intervals(dialogue))
    elif order == "redact_then_vc":       # D1
        asr = step_asr(audio)
        det = step_detect(asr, duration)
        audio, red = step_redact(audio, detection_to_intervals(det))
        audio = step_vc(audio)
    elif order == "vc_then_redact":       # D2
        audio = step_vc(audio)
        asr = step_asr(audio)             # 변환된 오디오에서 다시 ASR
        det = step_detect(asr, duration)  # 변환된 전사문에서 다시 탐지
        audio, red = step_redact(audio, detection_to_intervals(det))
    else:
        raise ValueError(f"알 수 없는 처리 순서: {order}")

    return ConditionOutput(
        condition=cond, audio=audio, pipeline_asr=asr, detection=det, redaction=red, call_log=log,
    )
