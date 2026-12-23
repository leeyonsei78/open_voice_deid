#!/usr/bin/env python3
"""CSL 투고 준비 패키지 자동 점검 (stdlib만 사용).

    python paper/csl/verify_submission.py

점검: 초록 ≤250단어, 키워드 1–7, Highlights 3–5불릿/각 ≤85자, 번호제 인용(첫 인용 순
1..N 연속, 모든 참고문헌 인용됨), 필수 절·표·그림 placeholder, 보고서 핵심 수치 존재,
금지 표현("익명화 보장"류) 부재. 실패 시 exit code 1.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD = HERE / "manuscript.md"
HL = HERE / "highlights.md"

REQUIRED_SECTIONS = [
    "## Abstract",
    "## 1. Introduction",
    "## 2. Related Work and Legal Background",
    "## 3. Task Formulation and Taxonomy",
    "## 4. Reproducible Testbed",
    "## 5. Experimental Setup",
    "## 6. Results",
    "## 7. Discussion",
    "## 8. Threats to Validity and Limitations",
    "## 9. Conclusions and Outlook",
    "## CRediT authorship contribution statement",
    "## Declaration of competing interest",
    "## Funding",
    "## Data availability",
    "## Declaration of generative AI and AI-assisted technologies in the writing process",
    "## References",
]

REQUIRED_NUMBERS = [
    "153", "216", "10.317", "0.0351", "0.0526", "0.1304", "1/314", "114", "314",
    "0.2038", "0.0701", "0.7666", "205.01", "−5.70",
]

FORBIDDEN = [
    "guarantees anonymity",
    "ensures anonymity",
    "fully anonymous",
    "anonymisation is guaranteed",
    "anonymization is guaranteed",
]


def expand_citation(inner: str) -> list[int]:
    nums: list[int] = []
    for part in inner.split(","):
        part = part.strip()
        if "–" in part or "-" in part:
            a, b = re.split(r"[–-]", part, maxsplit=1)
            nums.extend(range(int(a), int(b) + 1))
        else:
            nums.append(int(part))
    return nums


def main() -> int:
    errors: list[str] = []
    notes: list[str] = []
    if not MD.is_file():
        print("FAIL: manuscript.md not found")
        return 1
    text = MD.read_text(encoding="utf-8")
    body, _, refs = text.partition("## References")

    # Abstract
    m = re.search(r"## Abstract\s*\n+(.*?)\n+\*\*Keywords:\*\*", text, re.S)
    if not m:
        errors.append("abstract block not found")
        abstract_words = 0
    else:
        abstract = m.group(1).strip()
        abstract_words = len(abstract.split())
        if abstract_words > 250:
            errors.append(f"abstract has {abstract_words} words (>250)")
        if abstract_words < 100:
            errors.append(f"abstract suspiciously short: {abstract_words} words")
        notes.append(f"abstract words: {abstract_words} (limit 250)")

    # Keywords
    km = re.search(r"\*\*Keywords:\*\*\s*(.+)", text)
    if not km:
        errors.append("keywords line not found")
    else:
        kws = [k.strip() for k in km.group(1).split(";") if k.strip()]
        notes.append(f"keywords: {len(kws)} (1–7 allowed)")
        if not (1 <= len(kws) <= 7):
            errors.append(f"keywords count {len(kws)} outside 1–7")

    # Highlights
    if not HL.is_file():
        errors.append("highlights.md not found")
    else:
        bullets = [ln[2:].strip() for ln in HL.read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]
        notes.append(f"highlights: {len(bullets)} bullets; lengths {[len(b) for b in bullets]} (limit 85)")
        if not (3 <= len(bullets) <= 5):
            errors.append(f"highlights bullets {len(bullets)} outside 3–5")
        for b in bullets:
            if len(b) > 85:
                errors.append(f"highlight over 85 chars ({len(b)}): {b}")

    # Sections
    for sec in REQUIRED_SECTIONS:
        if sec not in text:
            errors.append(f"missing section: {sec}")

    # Tables and Figures
    for i in range(1, 8):
        if f"**Table {i}.**" not in body:
            errors.append(f"Table {i} caption not found")
    for i in range(1, 5):
        if f"**Figure {i}.**" not in body:
            errors.append(f"Figure {i} placeholder not found")

    # Citations
    ref_nums = [int(x) for x in re.findall(r"^\[(\d+)\]", refs, re.M)]
    if not ref_nums:
        errors.append("no numbered references found")
    else:
        expected = list(range(1, len(ref_nums) + 1))
        if ref_nums != expected:
            errors.append("reference list numbers are not 1..N consecutive")
        seen_order: list[int] = []
        for cm in re.finditer(r"\[(\d+(?:\s*[–-]\s*\d+)?(?:\s*,\s*\d+(?:\s*[–-]\s*\d+)?)*)\]", body):
            for n in expand_citation(cm.group(1)):
                if n not in seen_order:
                    seen_order.append(n)
        missing = sorted(set(expected) - set(seen_order))
        if missing:
            errors.append(f"references never cited in text: {missing}")
        extra = sorted(set(seen_order) - set(expected))
        if extra:
            errors.append(f"text cites numbers with no reference entry: {extra}")
        if seen_order != sorted(seen_order):
            firsts = [seen_order.index(n) + 1 for n in sorted(seen_order)]
            if firsts != sorted(firsts):
                errors.append("citations are not numbered in order of first appearance")
        notes.append(f"references: {len(ref_nums)} entries, all cited in first-appearance order")

    # Key numbers
    missing_numbers = [n for n in REQUIRED_NUMBERS if n not in text]
    if missing_numbers:
        errors.append(f"report key numbers missing: {missing_numbers}")

    # Forbidden phrases
    low = text.lower()
    for phrase in FORBIDDEN:
        if phrase in low:
            errors.append(f"forbidden phrasing present: '{phrase}'")

    words = len(body.split())
    notes.append(f"manuscript words (body incl. tables/appendices): {words}")
    notes.append(f"rough typeset estimate: {round(words / 520)}–{round(words / 420)} pages + references/figures")

    for n in notes:
        print("INFO:", n)
    if errors:
        for e in errors:
            print("FAIL:", e)
        return 1
    print("OK: CSL submission package checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
