import numpy as np
import pytest

from voicedeid.asr import MockAsr, attach_char_offsets
from voicedeid.detect import DeidTargetDetector, _classify_number_run
from voicedeid.metrics import detection_matches_gold
from voicedeid.schema import AsrResult, AsrWord, Category
from voicedeid.scripts_gen import generate_split


def _asr_from_text(text: str, prob: float = 0.95, dur_per_char: float = 0.05) -> AsrResult:
    """공백 토큰 단위 타임스탬프를 가진 가짜 ASR 결과 (문자 위치는 attach_char_offsets 가 채움)."""
    words = []
    t = 0.0
    for tok in text.split():
        w = AsrWord(word=tok, start=round(t, 3), end=round(t + dur_per_char * len(tok), 3), prob=prob)
        words.append(w)
        t += dur_per_char * len(tok) + 0.02
    return attach_char_offsets(AsrResult(text="", words=words, duration=t + 1.0))


def _detect_text(text, prob=0.95, cfg=None):
    det = DeidTargetDetector(cfg or {"base_margin_s": 0.06})
    asr = _asr_from_text(text, prob=prob)
    return asr, det.detect(asr, duration=asr.duration)


def test_number_rules_spoken_and_digits():
    cases = [
        ("성함은 홍길동이고 주민등록번호는 공공공육공육에 공공공공공공공입니다.", "rrn", Category.UNIQUE_ID, "0006060000000"),
        ("주민등록번호는 000101-0000000입니다.", "rrn", Category.UNIQUE_ID, "0001010000000"),
        ("전화번호는 공일공에 일이삼사오육칠팔이고요.", "phone", Category.PERSONAL_INFO, "01012345678"),
        ("연락처는 010-1234-5678입니다.", "phone", Category.PERSONAL_INFO, "01012345678"),
        ("카드번호는 1234-5678-9012-3456입니다.", "card", Category.CREDIT_INFO, "1234567890123456"),
        ("계좌는 110-123-456789로 받을게요.", "account", Category.CREDIT_INFO, "110123456789"),
    ]
    for text, subtype, cat, digits in cases:
        _, res = _detect_text(text)
        hits = [s for s in res.spans if s.subtype == subtype]
        assert len(hits) == 1, (text, [(s.subtype, s.text) for s in res.spans])
        s = hits[0]
        assert s.category == cat and s.is_number
        from voicedeid.ko_text import digits_from_text
        assert digits_from_text(s.text) == digits


def test_amount_rules_premium_payout_and_generic():
    cases = [
        ("월 보험료는 120,000원이에요.", "premium", 0.95),
        ("매달 납입하시는 보험료는 십이만 원이에요.", "premium", 0.95),
        ("보험금은 삼백오십만 원 정도로 예상돼요.", "payout", 0.95),
        ("예상 환급금은 1,250,000원 정도입니다.", "payout", 0.95),
        ("해지환급금은 3만 5천 원이에요.", "payout", 0.95),
        ("청구액은 12만 3천 원입니다.", "payout", 0.95),
        ("이번 달 납입 금액은 85,000원입니다.", "premium", 0.95),
        ("월 소득은 320만원 정도예요.", "amount", 0.95),
        ("대출 가능 금액은 1,000만원입니다.", "amount", 0.95),
        ("그냥 350만원이라고 생각했어요.", "amount", 0.72),
    ]
    for text, subtype, min_conf in cases:
        _, res = _detect_text(text)
        am = [s for s in res.spans if s.is_number and s.method == "rule_amount"]
        assert len(am) == 1, (text, [(s.subtype, s.text, s.method) for s in res.spans])
        s = am[0]
        assert s.subtype == subtype, (text, s.subtype)
        assert s.category == Category.CREDIT_INFO
        assert s.confidence >= min_conf - 1e-9, (text, s.confidence)
    # 단독 금액은 0.72 유지
    _, res = _detect_text("그냥 350만원이라고 생각했어요.")
    assert abs([s for s in res.spans if s.method == "rule_amount"][0].confidence - 0.72) < 0.02


def test_lexicon_categories():
    _, res = _detect_text("작년에 갑상선암 진단을 받고 수술을 했어요. 지금은 스타틴 복용 중이에요.")
    cats = {s.subtype: s.category for s in res.spans}
    assert cats["disease"] == Category.MEDICAL and cats["surgery"] == Category.MEDICAL and cats["medication"] == Category.MEDICAL
    _, res = _detect_text("지금은 회사원 일을 하고 있어요. 집에 시어머니도 계셔서요.")
    cats = {s.subtype: s.category for s in res.spans}
    assert cats["workplace"] == Category.PERSONAL_INFO and cats["family"] == Category.PERSONAL_INFO
    _, res = _detect_text("성함은 홍길동입니다. 주소는 가상구 허구로 123입니다.")
    cats = {s.subtype: s.category for s in res.spans}
    assert cats["name"] == Category.PERSONAL_INFO and cats["address"] == Category.PERSONAL_INFO


def test_classify_number_run():
    assert _classify_number_run("0006060000000")[1] == "rrn"
    assert _classify_number_run("1234567890123456")[1] == "card"
    assert _classify_number_run("01012345678")[1] == "phone"
    assert _classify_number_run("110123456789")[1] == "account"


def test_low_confidence_expands_margin():
    cfg = {"base_margin_s": 0.06, "low_conf_threshold": 0.6, "low_conf_extra_margin_s": 0.04}
    _, hi = _detect_text("보험금은 350만원 정도예요.", prob=0.95, cfg=cfg)
    _, lo = _detect_text("보험금은 350만원 정도예요.", prob=0.4, cfg=cfg)
    s_hi = [s for s in hi.spans if s.method == "rule_amount"][0]
    s_lo = [s for s in lo.spans if s.method == "rule_amount"][0]
    assert s_hi.margin == pytest.approx(0.06, abs=1e-6)
    assert s_lo.margin == pytest.approx(0.10, abs=1e-6)
    assert s_lo.confidence < s_hi.confidence


def test_no_false_positives_on_generated_dialogues():
    """대본의 비대상 문장(골드가 아닌 부분)에서는 탐지가 나오면 안 된다."""
    det = DeidTargetDetector({"base_margin_s": 0.06})
    for split in ("train", "test"):
        for d in generate_split(split, 12, 20261218):
            text = " ".join(t.text for t in d.turns)
            # turn 별 글로벌 문자 위치
            offsets, cur = [], 0
            for t in d.turns:
                offsets.append(cur)
                cur += len(t.text) + 1
            gold_spans = []
            for g in d.gold:
                base = offsets[[t.turn_id for t in d.turns].index(g.turn_id)]
                gold_spans.append((base + g.char_start, base + g.char_end))
            asr = _asr_from_text(text, prob=0.95)
            res = det.detect(asr, duration=asr.duration)
            for s in res.spans:
                ok = any(s.char_start < ge and s.char_end > gs for gs, ge in gold_spans)
                assert ok, (d.dialogue_id, s.subtype, s.text, s.method)


def test_insurance_premium_payout_detected_and_redacted_from_transcript(small_test_dialogue, small_test_audio, clean_asr):
    """보험료·보험금 발화가 탐지되고, redact 후 평가 전사에서 복원되지 않는다."""
    from voicedeid.redact import redact_audio
    from voicedeid.metrics import judge_leak
    from voicedeid.schema import RedactionInterval

    d = small_test_dialogue
    audio, sr = small_test_audio
    det = DeidTargetDetector({"base_margin_s": 0.06})
    gold_amt = [g for g in d.gold if g.subtype in ("premium", "payout")]
    assert gold_amt, "테스트 대화에 보험료/보험금 항목이 있어야 한다"
    # 평가용 전사(깨끗한 mock ASR)에서 원본은 복원된다
    asr = clean_asr.transcribe(audio, sr)
    assert all(judge_leak(g, asr).leak_type == "full" for g in gold_amt)

    # 탐지 → 제거
    asr_pipe = MockAsr(name="p", char_sub_rate=0.0, char_del_rate=0.0, char_ins_rate=0.0, time_jitter_s=0.0)
    pipe = asr_pipe.transcribe(audio, sr)
    res = det.detect(pipe, duration=len(audio) / sr)
    for g in gold_amt:
        assert detection_matches_gold(res, g), f"{g.subtype} {g.surface} 미탐지"
    ivs = [RedactionInterval(s.time_start, s.time_end, kind="detection", is_number=s.is_number, source_text=s.text)
           for s in res.spans]
    y, rr = redact_audio(audio, sr, ivs, method="silence")
    ev = clean_asr.transcribe(y, sr)
    for g in gold_amt:
        j = judge_leak(g, ev)
        assert j.leak_type == "none", f"{g.subtype} 복원됨: {j}"
