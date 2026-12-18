from voicedeid.ko_text import (
    digits_from_text,
    extract_digit_runs,
    iter_amount_matches,
    levenshtein,
    longest_common_substring_len,
    normalize_ko,
    parse_amount_text,
    spoken_digits,
)


def test_spoken_digits_roundtrip():
    assert spoken_digits("01012345678") == "공일공일이삼사오육칠팔"
    assert spoken_digits("320") == "삼이공"


def test_digits_from_text_spoken_and_arabic():
    assert digits_from_text("공일공에 일이삼사오육칠팔") == "01012345678"
    assert digits_from_text("전화번호는 010-1234-5678이고요") == "01012345678"
    assert digits_from_text("전화번호는 공일공에 일이삼사오육칠팔이고요") == "01012345678"
    assert digits_from_text("공일공에 이이이이삼삼삼삼이고요") == "01022223333"


def test_digits_from_text_handles_zero_and_josa():
    assert digits_from_text("공공공육공육에 공공공공공공공입니다") == "0006060000000"
    assert digits_from_text("제로영일이삼사오육칠") == "001234567"
    # 끝 '이'(2) 뒤에 조사 '이' 가 겹친 경우
    assert digits_from_text("연락처는 공일공에 구팔칠육오사삼이이 맞으세요?") == "01098765432"


def test_digits_from_text_ignores_isolated_numerals():
    assert digits_from_text("이번 일은 잘 될 거예요") == ""
    assert extract_digit_runs("이번 일은", min_digits=3) == []


def test_min_digits_filter():
    assert digits_from_text("예약은 14시이고요 3,600만원입니다", min_digits=8) == ""
    assert digits_from_text("예약은 14시이고요 3,600만원입니다", min_digits=3) == "3600"


def test_amount_parsing_digit_forms():
    cases = {
        "12만 3천 원": 123000,
        "3만 5천 원": 35000,
        "1,250,000원": 1250000,
        "350만원": 3500000,
        "120,000원": 120000,
        "3,600만원": 36000000,
    }
    for s, v in cases.items():
        assert parse_amount_text(s) == v, s
        ms = iter_amount_matches(f"말씀하신 금액은 {s} 입니다")
        assert len(ms) == 1 and ms[0].value == v, (s, ms)


def test_amount_parsing_spoken_forms():
    cases = {
        "삼백오십만 원": 3500000,
        "십이만 원": 120000,
        "팔만 오천 원": 85000,
        "구만 육천 원": 96000,
        "백이십오만 원": 1250000,
        "오천원": 5000,
        "십이만 삼천 원": 123000,
    }
    for s, v in cases.items():
        assert parse_amount_text(s) == v, s
        ms = iter_amount_matches(f"보험금은 {s} 정도")
        assert len(ms) == 1 and ms[0].value == v and ms[0].form == "spoken", (s, ms)


def test_amount_no_false_positive_words():
    for s in ["회사원", "사원", "이 원", "공사원", "공지사항"]:
        assert iter_amount_matches(s) == [], s


def test_normalize_and_distances():
    assert normalize_ko("성함은 홍길동, 입니다.") == "성함은홍길동입니다"
    assert longest_common_substring_len("01012345678", "2345678") == 7
    assert levenshtein("abcdef", "abcdef") == 0
    assert levenshtein("abc", "abd") == 1
    assert levenshtein("", "abc") == 3
