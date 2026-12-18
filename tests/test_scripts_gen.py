from collections import Counter

from voicedeid.ko_text import parse_amount_text
from voicedeid.schema import AMOUNT_SUBTYPES, Category
from voicedeid.scripts_gen import (
    CONSULTATION_TYPES,
    TEMPLATES,
    generate_dialogue,
    generate_split,
    templates_for_split,
)


def test_deterministic_same_seed():
    a = generate_split("test", 4, 123)
    b = generate_split("test", 4, 123)
    assert [x.dialogue_id for x in a] == [x.dialogue_id for x in b]
    for da, db in zip(a, b):
        assert [t.text for t in da.turns] == [t.text for t in db.turns]
        assert [(g.surface, g.canonical) for g in da.gold] == [(g.surface, g.canonical) for g in db.gold]


def test_gold_spans_consistent_and_all_four_categories():
    for split in ("train", "test"):
        for d in generate_split(split, 12, 20261218):
            cats = {g.category for g in d.gold}
            assert cats == set(Category), (d.dialogue_id, cats)
            for g in d.gold:
                turn = d.turn(g.turn_id)
                assert turn.text[g.char_start:g.char_end] == g.surface, (d.dialogue_id, g.surface)
                assert g.speaker_id == turn.speaker_id
            # 같은 대화 안에서 금액 canonical 중복 방지(번호류 누출 매칭 모호성 완화)
            amounts = [g.canonical for g in d.gold if g.subtype in AMOUNT_SUBTYPES]
            assert len(amounts) == len(set(amounts))


def test_category_slot_mapping():
    ds = generate_split("test", 12, 20261218)
    by_sub = {}
    for d in ds:
        for g in d.gold:
            by_sub.setdefault(g.subtype, set()).add(g.category)
    assert by_sub["name"] == {Category.PERSONAL_INFO}
    assert by_sub["phone"] == {Category.PERSONAL_INFO}
    assert by_sub["address"] == {Category.PERSONAL_INFO}
    assert by_sub["workplace"] == {Category.PERSONAL_INFO}
    assert by_sub["family"] == {Category.PERSONAL_INFO}
    assert by_sub["rrn"] == {Category.UNIQUE_ID}
    assert by_sub["card"] == {Category.CREDIT_INFO}
    assert by_sub["account"] == {Category.CREDIT_INFO}
    assert by_sub["premium"] == {Category.CREDIT_INFO}
    assert by_sub["payout"] == {Category.CREDIT_INFO}
    assert by_sub["amount"] == {Category.CREDIT_INFO}
    assert by_sub["disease"] == {Category.MEDICAL}
    assert by_sub["surgery"] == {Category.MEDICAL}
    assert by_sub["medication"] == {Category.MEDICAL}
    assert by_sub["test"] == {Category.MEDICAL}


def test_premium_and_payout_amounts_and_forms():
    ds = generate_split("test", 12, 20261218) + generate_split("train", 12, 20261218)
    subs = Counter(g.subtype for d in ds for g in d.gold)
    assert subs["premium"] >= 12 and subs["payout"] >= 8
    for d in ds:
        for g in d.gold:
            if g.subtype in AMOUNT_SUBTYPES:
                assert g.is_number and g.canonical.isdigit()
                assert str(parse_amount_text(g.surface)) == g.canonical, (g.surface, g.canonical)
    # 숫자형·수사형 금액 표기가 섞여 있다
    forms = Counter((g.subtype, g.form) for d in generate_split("test", 12, 20261218) for g in d.gold
                    if g.subtype in ("premium", "payout"))
    assert forms[("premium", "digits")] > 0 and forms[("premium", "spoken")] > 0
    assert forms[("payout", "digits")] > 0 and forms[("payout", "spoken")] > 0


def test_fictional_numbers_only():
    for d in generate_split("test", 12, 20261218):
        for g in d.gold:
            if g.subtype == "phone":
                assert g.canonical.startswith("010") and len(g.canonical) == 11
            if g.subtype == "rrn":
                assert g.canonical.endswith("0000000"), "주민등록번호 뒤 7자리는 0 인 허구값"
            if g.subtype == "address":
                assert any(w in g.surface for w in ("가상", "예시", "모형", "허구", "상상", "가짜", "공상"))


def test_split_template_and_speaker_disjoint():
    tr_t = {t.template_id for t in templates_for_split("train")}
    te_t = {t.template_id for t in templates_for_split("test")}
    assert tr_t and te_t and tr_t.isdisjoint(te_t)
    tr = generate_split("train", 12, 20261218)
    te = generate_split("test", 12, 20261218)
    tr_spk = {s.speaker_id for d in tr for s in d.speakers}
    te_spk = {s.speaker_id for d in te for s in d.speakers}
    assert tr_spk.isdisjoint(te_spk)
    assert all(d.split == "train" for d in tr) and all(d.split == "test" for d in te)
    # 상담 유형 라벨
    assert {d.consultation_type for d in tr} == set(CONSULTATION_TYPES.values())


def test_template_pool_has_four_profiles_per_type():
    assert len(TEMPLATES) == 20
    for t in TEMPLATES:
        assert t.split in ("train", "test")


def test_gold_times_filled_after_synthesis(small_test_dialogue, small_test_audio):
    d = small_test_dialogue
    audio, sr = small_test_audio
    for g in d.gold:
        assert g.time_start is not None and g.time_end is not None
        assert 0.0 <= g.time_start < g.time_end <= len(audio) / sr + 1e-6
    # 대화 안에서 정답 시간이 겹치지 않는다
    spans = sorted((g.time_start, g.time_end) for g in d.gold)
    for (a1, b1), (a2, b2) in zip(spans, spans[1:]):
        assert b1 <= a2 + 1e-6
