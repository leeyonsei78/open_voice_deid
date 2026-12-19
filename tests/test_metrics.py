import math

import numpy as np
import pytest

from voicedeid.ko_text import longest_common_substring_len
from voicedeid.metrics import (
    KeywordClassifier,
    TfidfCentroidClassifier,
    _amount_match,
    _digit_match,
    bootstrap_eer_ci,
    build_trials,
    classify_leak_cause,
    cluster_bootstrap_mean_ci,
    compute_eer,
    compute_o1,
    compute_u1,
    detection_matches_gold,
    fit_lda_projection,
    fit_plda_backend,
    build_plda_trials,
    gold_recognized_in_asr,
    holm_adjust,
    judge_leak,
    non_target_intervals,
    paired_cluster_bootstrap_diff,
)
from voicedeid.schema import (
    AsrResult,
    AsrWord,
    Category,
    DetectionResult,
    DetectionSpan,
    Dialogue,
    GoldItem,
    GoldItem as GI,
    LeakJudgment,
    RedactionInterval,
    RedactionResult,
    Turn,
)


def _words_asr(text, start=0.0, dur_per_char=0.05):
    words = []
    t = start
    for tok in text.split():
        words.append(AsrWord(tok, round(t, 3), round(t + dur_per_char * len(tok), 3), 0.9))
        t += dur_per_char * len(tok) + 0.02
    return AsrResult(text=" ".join(w.word for w in words), words=words, duration=t + 1)


# ---------------- EER ----------------
def test_eer_perfect_separation_is_zero():
    same = np.array([0.9, 0.85, 0.8, 0.95])
    diff = np.array([0.1, 0.2, 0.3, 0.15])
    eer, thr = compute_eer(same, diff)
    assert eer == pytest.approx(0.0, abs=1e-6)
    assert diff.max() <= thr <= same.min()


def test_eer_identical_distributions_is_half():
    x = np.linspace(0, 1, 5001)
    eer, _ = compute_eer(x, x)
    assert eer == pytest.approx(0.5, abs=0.01)


def test_eer_known_partial_overlap():
    # same: 3개가 diff 위, 1개가 아래 → 오거부 1/4 지점에서 오수락 1/4 → EER≈0.25
    same = np.array([0.9, 0.8, 0.7, 0.2])
    diff = np.array([0.6, 0.5, 0.4, 0.3])
    eer, _ = compute_eer(same, diff)
    assert 0.15 <= eer <= 0.30


def test_eer_empty_is_nan():
    eer, _ = compute_eer(np.array([]), np.array([0.1]))
    assert math.isnan(eer)


# ---------------- 누출 판정 ----------------
def test_digit_full_partial_none():
    phone = "01023456789"
    assert _digit_match(phone, "전화번호는 공일공에 이삼사오육칠팔구이고요")[0] == "full"
    assert _digit_match(phone, "번호는 010-2345-6789입니다")[0] == "full"
    lt, restored, matched = _digit_match(phone, "희미하게 0102 남았어요")  # 4자리 남음
    assert lt == "partial" and matched == 4
    assert _digit_match(phone, "아무 숫자도 없어요")[0] == "none"
    assert _digit_match(phone, "1234")[0] == "none"


def test_amount_full_partial_none():
    val = "3500000"  # 350만원
    assert _amount_match(val, "보험금은 350만원 정도")[0] == "full"
    assert _amount_match(val, "보험금은 삼백오십만 원 정도")[0] == "full"
    assert _amount_match(val, "보험금은 3,500,000원")[0] == "full"
    assert _amount_match("123000", "12만 3천 원입니다")[0] == "full"
    assert _amount_match("85000", "팔만 오천 원이에요")[0] == "full"
    assert _amount_match(val, "350만")[0] == "partial"
    assert _amount_match(val, "아무것도 없음")[0] == "none"


def _gold(subtype="phone", surface="010-2345-6789", canonical="01023456789", is_number=True,
          t0=1.0, t1=1.4, cat=Category.PERSONAL_INFO, item_id="g0", turn_id="t0"):
    return GoldItem(item_id=item_id, dialogue_id="d0", category=cat, subtype=subtype, surface=surface,
                    canonical=canonical, is_number=is_number, turn_id=turn_id, speaker_id="spk",
                    char_start=0, char_end=len(surface), time_start=t0, time_end=t1)


def test_judge_leak_uses_local_window_and_normalization():
    g = _gold(subtype="disease", surface="갑상선암", canonical="갑상선암", is_number=False, cat=Category.MEDICAL)
    asr = _words_asr("작년에 갑상선암 진단을 받았어요", start=0.5)
    j = judge_leak(g, asr)
    assert j.leak_type == "full"
    # 창 밖 텍스트는 무시
    asr_far = AsrResult(text="갑상선암", words=[AsrWord("갑상선암", 10.0, 10.5, 0.9)], duration=20)
    assert judge_leak(g, asr_far).leak_type == "none"
    # 금액 항목은 수사형도 복원으로 인정
    ga = _gold(subtype="payout", surface="삼백오십만 원", canonical="3500000", is_number=True,
               cat=Category.CREDIT_INFO)
    asr2 = _words_asr("보험금은 삼백오십만 원 정도예요", start=0.5)
    assert judge_leak(ga, asr2).leak_type == "full"


# ---------------- E1 ----------------
def test_classify_leak_cause_rules():
    g = _gold()
    leak = LeakJudgment(item_id="g0", category="personal_info", subtype="phone", is_number=True, leak_type="full")
    det_ok = DetectionResult(spans=[DetectionSpan(
        det_id="d0", category=Category.PERSONAL_INFO, subtype="phone", text="010-2345-6789",
        char_start=0, char_end=13, time_start=0.9, time_end=1.5, raw_time_start=1.0, raw_time_end=1.4,
        confidence=0.9, method="rule", is_number=True)])
    red_partial = RedactionResult(intervals=[RedactionInterval(1.0, 1.1)])
    red_full = RedactionResult(intervals=[RedactionInterval(0.9, 1.5)])
    asr_ok = _words_asr("전화번호는 010-2345-6789입니다", start=0.9)
    asr_bad = _words_asr("전화번호는 010-2345-6780입니다", start=0.9)

    # 1) 탐지 커버 + 제거 부족 → time_alignment_error
    assert classify_leak_cause(g, leak, det_ok, red_partial, asr_ok) == "time_alignment_error"
    # 2) 탐지 커버 + 98% 이상 제거 → other
    assert classify_leak_cause(g, leak, det_ok, red_full, asr_ok) == "other"
    # 3) 탐지 없음 + ASR 도 못 받아씀 → asr_error
    assert classify_leak_cause(g, leak, None, RedactionResult(intervals=[]), asr_bad) == "asr_error"
    # 4) 탐지 없음 + ASR 은 맞췄는데 사전에 없음 → detection_miss
    g2 = _gold(subtype="rare_event_open", surface="뉴스에 나온 그 사건", canonical="뉴스에 나온 그 사건",
               is_number=False, t0=1.0, t1=1.4, cat=Category.PERSONAL_INFO)
    asr_text = AsrResult(text="뉴스에 나온 그 사건", words=[AsrWord("뉴스에", 1.0, 1.1, 0.9), AsrWord("나온", 1.1, 1.2, 0.9),
                                                    AsrWord("그", 1.2, 1.3, 0.9), AsrWord("사건", 1.3, 1.4, 0.9)], duration=3)
    assert classify_leak_cause(g2, leak, None, RedactionResult(intervals=[]), asr_text) == "detection_miss"
    # 5) 탐지했지만 시간이 어긋나 구간 미겹침 → time_alignment_error
    det_shift = DetectionResult(spans=[DetectionSpan(
        det_id="d0", category=Category.PERSONAL_INFO, subtype="phone", text="010-2345-6789",
        char_start=0, char_end=13, time_start=2.0, time_end=2.6, raw_time_start=2.0, raw_time_end=2.5,
        confidence=0.9, method="rule", is_number=True)])
    assert classify_leak_cause(g, leak, det_shift, RedactionResult(intervals=[RedactionInterval(2.0, 2.6)]), asr_ok) == "time_alignment_error"
    # 6) 오라클 제거 규칙
    assert classify_leak_cause(g, leak, None, red_partial, None, oracle=True) == "time_alignment_error"
    assert classify_leak_cause(g, leak, None, red_full, None, oracle=True) == "other"


def test_detection_matches_gold_and_recognition():
    g = _gold()
    det = DetectionResult(spans=[DetectionSpan(
        det_id="d0", category=Category.PERSONAL_INFO, subtype="phone", text="010-2345-6789",
        char_start=0, char_end=13, time_start=0.9, time_end=1.5, raw_time_start=1.0, raw_time_end=1.4,
        confidence=0.9, method="rule", is_number=True)])
    assert detection_matches_gold(det, g)
    assert not detection_matches_gold(None, g)
    asr_ok = AsrResult(text="010-2345-6789", words=[AsrWord("010-2345-6789", 1.0, 1.4, 0.9)], duration=3)
    assert gold_recognized_in_asr(g, asr_ok)
    asr_bad = AsrResult(text="010-2345-6780", words=[AsrWord("010-2345-6780", 1.0, 1.4, 0.9)], duration=3)
    assert not gold_recognized_in_asr(g, asr_bad)
    # 금액은 수사형도 인정
    ga = _gold(subtype="premium", surface="십이만 원", canonical="120000", cat=Category.CREDIT_INFO)
    asr_amt = AsrResult(text="십이만 원", words=[AsrWord("십이만", 1.0, 1.2, 0.9), AsrWord("원", 1.2, 1.3, 0.9)], duration=3)
    assert gold_recognized_in_asr(ga, asr_amt)


# ---------------- O1 / U1 ----------------
def _mini_dialogue():
    turns = [Turn(turn_id="t0", index=0, speaker_id="spk", role="customer",
                  text="전화번호는 010-2345-6789이고 보험료는 십이만 원입니다.", start=0.0, end=4.0)]
    gold = [
        _gold(item_id="g0", subtype="phone", surface="010-2345-6789", canonical="01023456789", t0=1.0, t1=1.4),
        _gold(item_id="g1", subtype="premium", surface="십이만 원", canonical="120000", t0=2.5, t1=3.0,
              cat=Category.CREDIT_INFO),
    ]
    for g in gold:
        i = turns[0].text.index(g.surface)
        g.char_start, g.char_end = i, i + len(g.surface)
    return Dialogue(dialogue_id="d0", template_id="t", consultation_type="보험금_청구", split="test", seed=0,
                    speakers=[], turns=turns, gold=gold, duration=4.0)


def test_o1_and_non_target_intervals():
    d = _mini_dialogue()
    ns = non_target_intervals(d.gold, 4.0)
    assert ns == [(0.0, 1.0), (1.4, 2.5), (3.0, 4.0)]
    red = RedactionResult(intervals=[RedactionInterval(0.8, 1.6), RedactionInterval(2.3, 2.7)])
    o1, over, total = compute_o1(d.gold, red, 4.0)
    # 비대상 구간과 겹친 길이: (0.8~1.0)=0.2 + (1.4~1.6)=0.2 + (2.3~2.5)=0.2 = 0.6 ; 전체 비대상 = 3.1
    assert over == pytest.approx(0.6, abs=1e-6)
    assert total == pytest.approx(3.1, abs=1e-6)
    assert o1 == pytest.approx(0.6 / 3.1, abs=1e-6)
    assert compute_o1(d.gold, None, 4.0)[0] == 0.0


def test_u1_cer_basic():
    d = _mini_dialogue()
    ref = "전화번호는 이고 보험료는 입니다"  # 금액·번호 표면 제거 후 정규화
    from voicedeid.ko_text import normalize_ko
    assert len(normalize_ko(ref)) > 0
    asr = AsrResult(text="", words=[
        AsrWord("전화번호는", 0.5, 0.9, 0.9), AsrWord("이고", 1.5, 1.7, 0.9),
        AsrWord("보험료는", 2.0, 2.4, 0.9), AsrWord("십이만", 2.5, 2.8, 0.9), AsrWord("원입니다.", 2.8, 3.2, 0.9),
    ], duration=4.0)
    errors, ref_len, u1 = compute_u1(d, asr, redaction=None)
    assert ref_len == len(normalize_ko("전화번호는 이고 보험료는 입니다"))
    assert errors == 0 and u1 == 0.0
    # 단어가 빠지면 오류가 늘어난다
    asr2 = AsrResult(text="", words=[AsrWord("전화번호는", 0.5, 0.9, 0.9), AsrWord("보험료는", 2.0, 2.4, 0.9)], duration=4.0)
    e2, rl2, u2 = compute_u1(d, asr2, redaction=None)
    assert e2 > 0 and u2 == pytest.approx(e2 / rl2)


# ---------------- 통계 ----------------
def test_holm_adjust():
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([0.5])[0] == pytest.approx(0.5)
    out = holm_adjust([0.02, float("nan")])
    assert out[0] == pytest.approx(0.02) and math.isnan(out[1])


def test_cluster_bootstrap_ci_and_determinism():
    vals = [1, 1, 0, 0, 1, 0, 1, 1]
    clusters = ["a", "a", "a", "b", "b", "b", "c", "c"]
    mean, lo, hi, boot = cluster_bootstrap_mean_ci(vals, clusters, n_boot=300, seed=1)
    assert mean == pytest.approx(5 / 8)
    assert lo <= mean <= hi and 0 <= lo <= hi <= 1
    m2, lo2, hi2, _ = cluster_bootstrap_mean_ci(vals, clusters, n_boot=300, seed=1)
    assert (mean, lo, hi) == (m2, lo2, hi2)
    # 모두 같은 값이면 CI도 그 값
    m3, lo3, hi3, _ = cluster_bootstrap_mean_ci([1, 1, 1, 1], ["x", "x", "y", "y"], n_boot=50, seed=0)
    assert (m3, lo3, hi3) == (1.0, 1.0, 1.0)


def test_paired_cluster_bootstrap_diff_sign_and_ci():
    a = [1, 1, 0, 0, 1, 0]
    b = [0, 0, 0, 0, 0, 0]
    cl = ["s1", "s1", "s1", "s2", "s2", "s2"]
    diff, lo, hi, p = paired_cluster_bootstrap_diff(a, b, cl, n_boot=500, seed=2)
    assert diff == pytest.approx(0.5)
    assert lo <= diff <= hi and p < 0.2


def test_build_trials_and_eer_ci_and_lda_projection():
    rng = np.random.default_rng(0)
    # 두 화자: 화자별 방향이 뚜렷한 임베딩
    enroll, trial = [], []
    for spk, base in (("s1", np.array([1.0, 0.0, 0.0])), ("s2", np.array([0.0, 1.0, 0.0]))):
        for k in range(4):
            v = base + 0.01 * rng.standard_normal(3)
            v = v / np.linalg.norm(v)
            enroll.append((f"{spk}_u{k}", spk, v.astype(np.float32)))
            trial.append((f"{spk}_u{k}", spk, v.astype(np.float32)))
    tr = build_trials(enroll, trial, max_diff_pairs=100)
    assert tr.labels.sum() == (4 * 3) * 2  # 같은 화자 쌍: 화자당 4*3
    assert tr.eer() == pytest.approx(0.0, abs=1e-6)
    base, lo, hi = bootstrap_eer_ci(tr, n_boot=50, seed=0)
    assert base == pytest.approx(0.0, abs=1e-6)
    X = np.vstack([v for _, _, v in enroll])
    labels = [s for _, s, _ in enroll]
    W = fit_lda_projection(X, labels, max_dim=2)
    assert W.shape == (3, 2)
    assert np.all(np.isfinite(W))


def test_plda_backend_same_speaker_scores_higher_and_is_deterministic():
    rng = np.random.default_rng(4)
    enroll, trial, train, labels = [], [], [], []
    for spk, base in (("s1", np.array([1.0, 0.0, 0.0, 0.0])),
                      ("s2", np.array([0.0, 1.0, 0.0, 0.0])),
                      ("s3", np.array([0.0, 0.0, 1.0, 0.0]))):
        for k in range(5):
            vec = (base + 0.02 * rng.standard_normal(4)).astype(np.float32)
            train.append((f"{spk}_train{k}", spk, vec))
            labels.append(spk)
        for k in range(3):
            vec = (base + 0.02 * rng.standard_normal(4)).astype(np.float32)
            enroll.append((f"{spk}_enroll{k}", spk, vec))
            trial.append((f"{spk}_trial{k}", spk, vec))
    model = fit_plda_backend(np.vstack([v for _, _, v in train]), labels, max_dim=2)
    tri = build_plda_trials(enroll, trial, model, max_diff_pairs=100, seed=3)
    assert tri.scores.size > 0
    assert float(np.mean(tri.scores[tri.labels == 1])) > float(np.mean(tri.scores[tri.labels == 0]))
    model2 = fit_plda_backend(np.vstack([v for _, _, v in train]), labels, max_dim=2)
    tri2 = build_plda_trials(enroll, trial, model2, max_diff_pairs=100, seed=3)
    assert np.array_equal(tri.scores, tri2.scores)


# ---------------- U2 ----------------
def test_tfidf_classifier_and_keyword_classifier():
    docs = [
        "보험금 청구를 위해 진단서와 영수증을 보내주세요",
        "보험금 청구 접수 도와드리겠습니다 입원 서류",
        "대출 한도와 금리를 안내해 드리겠습니다",
        "대출 가능 금액과 상환 기간을 확인합니다",
    ]
    labels = ["보험금_청구", "보험금_청구", "대출_문의", "대출_문의"]
    clf = TfidfCentroidClassifier().fit(docs, labels)
    pred = clf.predict(["입원해서 보험금 청구하고 싶어요 진단서 있습니다", "대출 상환 기간이 궁금해요"])
    assert pred == ["보험금_청구", "대출_문의"]
    kw = KeywordClassifier()
    assert kw.predict(["만기 환급금을 받고 싶어요", "주소를 변경하려고요"]) == ["만기_안내", "계약_변경"]
