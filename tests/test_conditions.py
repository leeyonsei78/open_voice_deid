import numpy as np
import pytest

from voicedeid.conditions import Services, run_condition
from voicedeid.schema import (
    AsrResult,
    AsrWord,
    Category,
    DetectionResult,
    DetectionSpan,
    Dialogue,
    GoldItem,
    Turn,
    get_condition,
)


def _mini_dialogue():
    turn = Turn(turn_id="t0", index=0, speaker_id="spk_c", role="customer", text="전화번호는 010-1234-5678입니다.", start=0.0, end=1.2)
    gold = GoldItem(
        item_id="g0", dialogue_id="d0", category=Category.PERSONAL_INFO, subtype="phone",
        surface="010-1234-5678", canonical="01012345678", is_number=True,
        turn_id="t0", speaker_id="spk_c", char_start=6, char_end=19,
        time_start=0.4, time_end=0.9, form="digits",
    )
    return Dialogue(
        dialogue_id="d0", template_id="t", consultation_type="보험금_청구", split="test", seed=0,
        speakers=[], turns=[turn], gold=[gold], duration=1.2,
    )


class StubAsr:
    def __init__(self, log):
        self.log = log

    def transcribe(self, audio, sr):
        self.log.append(("asr", round(float(np.sum(audio)), 4)))
        word = AsrWord("010-1234-5678", 0.45, 0.95, 0.95, 0, 13)
        return AsrResult(text=word.word, words=[word], model_id="stub-asr", duration=len(audio) / sr)


class StubDetector:
    def __init__(self, log):
        self.log = log

    def detect(self, asr, duration=None):
        self.log.append(("detect", asr.text))
        span = DetectionSpan(
            det_id="d0", category=Category.PERSONAL_INFO, subtype="phone", text="010-1234-5678",
            char_start=0, char_end=13, time_start=0.35, time_end=1.05,
            raw_time_start=0.45, raw_time_end=0.95, confidence=0.9, method="stub",
            margin=0.1, is_number=True,
        )
        return DetectionResult(spans=[span], detector_id="stub", duration=duration or 1.2)


class StubVc:
    """오디오를 0.5배로 줄여 '변환됨'을 표시한다."""

    def __init__(self, log):
        self.log = log

    def process(self, audio, sr, rng=None, segment_bounds=None):
        self.log.append(("vc", round(float(np.sum(audio)), 4)))
        return (audio * 0.5).astype(np.float32)


def _services(log):
    return Services(pipeline_asr=StubAsr(log), detector=StubDetector(log), anonymizer=StubVc(log),
                    redaction_method="silence", length_norm={"enabled": True, "duration_s": 0.8}, base_seed=0)


def _names(log):
    return [c[0] for c in log]


def test_call_order_per_condition():
    d = _mini_dialogue()
    audio = np.full(32000, 0.1, dtype=np.float32)  # 2.0초 (합 = 3200)
    expected = {
        "A": [],
        "B": ["vc"],
        "C": ["asr", "detect", "redact"],
        "D1": ["asr", "detect", "redact", "vc"],
        "D2": ["vc", "asr", "detect", "redact"],
        "S": ["redact"],
    }
    outputs = {}
    for cid, exp in expected.items():
        log = []
        out = run_condition(d, audio, 16000, get_condition(cid), _services(log))
        assert out.call_log == exp, (cid, out.call_log)
        outputs[cid] = out

    # D2: VC 가 먼저(합=1600) → ASR·탐지·제거는 변환된 오디오에서 다시 수행
    log_d2 = []
    out2 = run_condition(d, audio, 16000, get_condition("D2"), _services(log_d2))
    assert log_d2[0][0] == "vc" and log_d2[0][1] == pytest.approx(3200.0, rel=1e-3)
    assert log_d2[1][0] == "asr" and log_d2[1][1] == pytest.approx(1600.0, rel=1e-3)  # 변환된 오디오로 ASR
    # D1: ASR 은 원본에서, VC 는 제거 후 오디오에
    log_d1 = []
    out1 = run_condition(d, audio, 16000, get_condition("D1"), _services(log_d1))
    assert log_d1[0][0] == "asr" and log_d1[0][1] == pytest.approx(3200.0, rel=1e-3)
    assert log_d1[2][0] == "vc"
    # B: VC 만
    log_b = []
    run_condition(d, audio, 16000, get_condition("B"), _services(log_b))
    assert len(log_b) == 1 and log_b[0][0] == "vc" and log_b[0][1] == pytest.approx(3200.0, rel=1e-3)
    # D2 출력은 D1 처럼 VC 결과를 반영(합이 작아짐)
    assert float(np.sum(out2.audio)) < float(np.sum(audio))


def test_oracle_uses_exact_gold_interval():
    d = _mini_dialogue()
    audio = np.full(32000, 0.1, dtype=np.float32)
    log = []
    out = run_condition(d, audio, 16000, get_condition("S"), _services(log))
    assert out.redaction is not None and len(out.redaction.intervals) == 1
    iv = out.redaction.intervals[0]
    assert iv.kind == "oracle"
    assert iv.start == pytest.approx(0.4) and iv.end == pytest.approx(0.9)
    assert np.all(out.audio[int(0.4 * 16000): int(0.9 * 16000)] == 0.0)


def test_length_normalized_variants():
    d = _mini_dialogue()
    audio = np.full(32000, 0.1, dtype=np.float32)
    # D1(길이 정규화 없음): 탐지 구간 그대로 0.35~1.05
    out_plain = run_condition(d, audio, 16000, get_condition("D1"), _services([]))
    assert out_plain.redaction.length_normalized is False
    iv = out_plain.redaction.intervals[0]
    assert (iv.start, iv.end) == pytest.approx((0.35, 1.05))
    # D1_LN: 번호(is_number) 구간이 가운데(0.7) 기준으로 균일 길이 0.8초(0.3~1.1)로 늘어난다
    out_ln = run_condition(d, audio, 16000, get_condition("D1_LN"), _services([]))
    assert out_ln.redaction.length_normalized is True
    iv2 = out_ln.redaction.intervals[0]
    assert iv2.normalized is True and iv2.end - iv2.start == pytest.approx(0.8, abs=1e-3)
    assert iv2.start == pytest.approx(0.3, abs=1e-3)
    # S_LN: 정답 구간(0.4~0.9, 0.5초)이 0.8초로 늘어난다 (가운데 0.65 → 0.25~1.05)
    out_sln = run_condition(d, audio, 16000, get_condition("S_LN"), _services([]))
    assert out_sln.redaction.length_normalized is True
    iv3 = out_sln.redaction.intervals[0]
    assert iv3.normalized is True and iv3.end - iv3.start == pytest.approx(0.8, abs=1e-3)


def test_unknown_condition_raises():
    with pytest.raises(KeyError):
        get_condition("ZZZ")
