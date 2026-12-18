"""한국어 텍스트 정규화 유틸.

- 숫자 수사(공일공, 일이삼사 ...)를 숫자로 바꾸는 '숫자열 추출'
- 문자 매칭용 정규화(공백·문장부호 제거)
- 편집거리(Levenshtein) / 최장공통부분문자열 길이
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np

# 한 글자 수사 → 숫자. '제로'는 두 글자라 따로 처리한다.
NUMERAL_SINGLE: dict[str, str] = {
    "공": "0",
    "영": "0",
    "일": "1",
    "이": "2",
    "삼": "3",
    "사": "4",
    "오": "5",
    "육": "6",
    "칠": "7",
    "팔": "8",
    "구": "9",
}
NUMERAL_WORDS: dict[str, str] = {"제로": "0"}

# 숫자열 안에서 허용하는 연결 문자열(말로 읽을 때 숫자 사이에 끼는 것들)
_CONNECTORS: tuple[str, ...] = ("하고", "대시", "에", "는", "요")
_SEPARATORS = set(" \t\r\n-.,·")


@dataclass
class DigitRun:
    """전사문에서 추출한 숫자열과 원문 위치."""

    digits: str
    start: int              # 원문 첫 숫자 글자 위치
    end: int                # 원문 마지막 숫자 글자 다음 위치 (exclusive)
    positions: list[tuple[int, int]]  # 각 숫자 글자의 (시작, 끝) 원문 위치


def _digit_at(text: str, i: int) -> tuple[str, int] | None:
    """text[i:]가 숫자 글자로 시작하면 (숫자, 길이)를 돌려준다."""
    for w, d in NUMERAL_WORDS.items():
        if text.startswith(w, i):
            return d, len(w)
    ch = text[i]
    if ch in NUMERAL_SINGLE:
        return NUMERAL_SINGLE[ch], 1
    if ch.isdigit() and ch.isascii():
        return ch, 1
    return None


def extract_digit_runs(text: str, min_digits: int = 8) -> list[DigitRun]:
    """음성 전사문에서 숫자열을 뽑는다.

    숫자로 읽히는 한글 수사(공·영·일·이·…·구)와 아스키 숫자를 모두 숫자로 보고,
    숫자 사이의 공백·구두점·연결어('에', '하고', '대시' …)는 건너뛰며 이어 붙인다.
    결과가 min_digits 미만인 숫자열은 버린다(일반 단어 속 '이', '사' 등의 오탐 방지).
    """
    runs: list[DigitRun] = []
    n = len(text)
    i = 0
    while i < n:
        d = _digit_at(text, i)
        if d is None:
            i += 1
            continue
        digits: list[str] = []
        positions: list[tuple[int, int]] = []
        ch, ln = d
        digits.append(ch)
        positions.append((i, i + ln))
        j = i + ln
        last_end = j
        while j < n:
            k = j
            # 숫자 사이의 공백·기호와 연결어('에', '하고', '대시' …)를 번갈아 건너뛴다
            while True:
                moved = False
                while k < n and text[k] in _SEPARATORS:
                    k += 1
                    moved = True
                for conn in _CONNECTORS:
                    if text.startswith(conn, k):
                        k += len(conn)
                        moved = True
                        break
                if not moved:
                    break
            d2 = _digit_at(text, k) if k < n else None
            if d2 is None:
                break
            # '이고/이다/이에요…' 의 주격 조사 '이' 는 숫자 2 로 먹지 않는다
            if text[k] == "이":
                tail = text[k + 1: k + 4]
                particle = tail.startswith(("고", "다", "면", "나", "라", "야", "죠", "지", "랑", "든")) or tail.startswith(("에요", "예요", "라고", "지만", "라도", "라는"))
                # '…삼이이 맞아요' 처럼 숫자 끝 '이'(2) 뒤에 조사 '이' 가 겹친 경우
                prev_is_i = k > 0 and text[k - 1] == "이" and positions and positions[-1][1] == k and len(digits) > 0
                if particle or (prev_is_i and (text[k + 1: k + 2] in (" ", "", ".", ",") or tail.startswith(("입", "에")))):
                    break
            ch2, ln2 = d2
            digits.append(ch2)
            positions.append((k, k + ln2))
            last_end = k + ln2
            j = k + ln2
        if len(digits) >= min_digits:
            runs.append(DigitRun("".join(digits), positions[0][0], last_end, positions))
        i = last_end
    return runs


def digits_from_text(text: str, min_digits: int = 8) -> str:
    """숫자열들을 이어 붙여 하나의 숫자 문자열로 돌려준다."""
    return "".join(r.digits for r in extract_digit_runs(text, min_digits=min_digits))


# ---------------------------------------------------------------------------
# 금액(보험료·보험금·소득·대출 등) 표현 -- 숫자형과 한국어 수사형을 모두 파싱
# ---------------------------------------------------------------------------
SINO_DIGITS: dict[str, int] = {
    "영": 0, "공": 0, "일": 1, "이": 2, "삼": 3, "사": 4,
    "오": 5, "육": 6, "칠": 7, "팔": 8, "구": 9,
}
SINO_UNITS: dict[str, int] = {"십": 10, "백": 100, "천": 1000}
_SINO_ATOM_CHARS = "".join(SINO_DIGITS) + "".join(SINO_UNITS)
_AMOUNT_ATOM = rf"(?:\d[\d,]*|[{_SINO_ATOM_CHARS}]+)"
_AMOUNT_UNIT = r"(?:만|천|백|십)?"
# 예: "1,250,000원", "350만원", "12만 3천 원", "삼백오십만 원", "팔만 오천 원"
RE_AMOUNT = re.compile(rf"(?:{_AMOUNT_ATOM}\s*{_AMOUNT_UNIT}\s*)+원")


@dataclass
class AmountMatch:
    text: str
    start: int
    end: int
    value: int          # 원 단위 정수
    digits: str         # str(value)
    form: str           # "digits" | "spoken"


def _parse_under_10000(s: str) -> int | None:
    """'12', '3천', '삼백오십', '백이십오', '오천' 같은 만 미만 조각을 정수로."""
    if not s:
        return 0
    if all(ch.isdigit() for ch in s):
        return int(s)
    total = 0
    cur = 0
    have = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch.isdigit():
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            cur = int(s[i:j])
            have = True
            i = j
            continue
        if ch in SINO_DIGITS:
            cur = SINO_DIGITS[ch]
            have = True
            i += 1
            continue
        if ch in SINO_UNITS:
            total += (cur if have and cur != 0 else 1) * SINO_UNITS[ch]
            cur = 0
            have = False
            i += 1
            continue
        return None
    return total + (cur if have else 0)


def parse_amount_text(s: str) -> int | None:
    """금액 표기 문자열을 원 단위 정수로 바꿑다. 예: '12만 3천 원'→123000, '삼백오십만 원'→3500000."""
    t = s.strip()
    if t.endswith("원"):
        t = t[:-1]
    t = t.replace(" ", "").replace(",", "")
    if not t:
        return None
    for ch in t:
        if not (ch.isdigit() or ch in SINO_DIGITS or ch in SINO_UNITS or ch == "만"):
            return None
    if "만" in t:
        parts = t.split("만")
        if len(parts) > 2:
            return None
        high = _parse_under_10000(parts[0])
        low = _parse_under_10000(parts[1]) if len(parts) > 1 and parts[1] else 0
        if high is None or low is None:
            return None
        return high * 10000 + low
    return _parse_under_10000(t)


def is_valid_amount_token(token: str) -> bool:
    """'사원'(회사원), '공사원' 같은 오탐을 걸러낸다: 숫자 또는 십·백·천·만 단위가 있어야 한다."""
    body = token[:-1] if token.endswith("원") else token
    if any(ch.isdigit() for ch in body):
        return True
    return any(ch in SINO_UNITS or ch == "만" for ch in body)


def iter_amount_matches(text: str) -> list[AmountMatch]:
    """텍스트에서 금액 표현을 차례로 찾아 (원 단위 정수, 숫자형/수사형)을 돌려준다."""
    out: list[AmountMatch] = []
    for m in RE_AMOUNT.finditer(text):
        tok = m.group(0)
        if not is_valid_amount_token(tok):
            continue
        val = parse_amount_text(tok)
        if val is None or val <= 0:
            continue
        form = "digits" if any(ch.isdigit() for ch in tok) else "spoken"
        out.append(AmountMatch(text=tok, start=m.start(), end=m.end(), value=val, digits=str(val), form=form))
    return out


def spoken_digits(digits: str) -> str:
    """숫자 문자열을 한국어 한글 수사로 읽는다. 예) '010' -> '공일공'."""
    table = "공일이삼사오육칠팔구"
    out = []
    for ch in digits:
        if ch.isdigit():
            out.append(table[int(ch)])
        else:
            out.append(ch)
    return "".join(out)


def normalize_ko(text: str) -> str:
    """문자 매칭용 정규화: NFKC, 소문자, 한글·영문·숫자만 남기고 공백·문장부호 제거."""
    text = unicodedata.normalize("NFKC", text).lower()
    out = []
    for ch in text:
        if ch.isalnum() or ("가" <= ch <= "힣"):
            out.append(ch)
    return "".join(out)


def longest_common_substring_len(a: str, b: str) -> int:
    """두 문자열의 최장 공통 부분문자열 길이."""
    if not a or not b:
        return 0
    prev = np.zeros(len(b) + 1, dtype=np.int32)
    best = 0
    for ca in a:
        cur = np.zeros(len(b) + 1, dtype=np.int32)
        eq = np.array([ca == cb for cb in b], dtype=np.int32)
        cur[1:] = (prev[:-1] + 1) * eq
        best = max(best, int(cur.max()))
        prev = cur
    return best


def levenshtein(a: str, b: str) -> int:
    """문자 단위 편집거리(치환·삭제·삽입 각 1)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = np.arange(len(b) + 1, dtype=np.int32)
    for i, ca in enumerate(a, start=1):
        cur = np.empty(len(b) + 1, dtype=np.int32)
        cur[0] = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return int(prev[-1])
