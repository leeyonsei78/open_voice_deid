"""저장된 main run의 test 누출 원인을 사후 분해한다.

이 스크립트는 ``raw.jsonl``과 ``manifest.json``만 읽으며 ASR·탐지기·LLM을
호출하지 않는다. 합성 대본의 ``gold surface``는 manifest의 seed와 저장소의
결정적 대본 생성기를 사용해 복원한다.

판정 기준(문서 ``docs/누출원인_분석.md``에도 고정해 둔다):

* ``NORMALIZATION``: NFKC·소문자화 후 공백/쉼표/문장부호를 제거한다. 숫자
  항목은 아라비아 숫자와 한글 한 자리 수사를 같은 숫자로 보고, 금액은
  ``parse_amount_text``와 같은 원 단위 정수로 비교한다.
* ``OVERLAP_THRESHOLD``: 제거 interval이 gold 시간 구간을 덮은 비율이
  0.50 이상이면 절반 이상으로 본다.
* ``FULL_COVERAGE_THRESHOLD``: 제거 interval의 합집합이 gold 구간을 100% 덮으면
  전부 덮은 것으로 본다.

원인 우선순위:

1. 전부 덮었는데도 leak이면 ``평가 STT 복원``.
2. 텍스트로 같은 항목을 탐지했지만 제거 coverage가 50% 미만이면
   ``탐지했지만 시각 어긋남``.
3. coverage가 50% 이상이면서 100% 미만이면 ``일부만 지움``.
4. 위 조건이 아니고 탐지 시간 span이 없으면 pipeline ASR에 gold가 있는지에
   따라 ``STT는 맞았지만 탐지 못함`` 또는 ``STT 오인식으로 탐지 못함``.

``runs``의 입력 run은 읽기 전용이고, ``--out`` 아래에 CSV만 생성한다.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voicedeid.ko_text import extract_digit_runs, iter_amount_matches  # noqa: E402
from voicedeid.scripts_gen import generate_split  # noqa: E402


# ---------------------------------------------------------------------------
# 분석 프로토콜: 이 값들은 결과 해석의 일부이므로 변경 시 문서도 갱신한다.
# ---------------------------------------------------------------------------
OVERLAP_THRESHOLD = 0.50
FULL_COVERAGE_THRESHOLD = 1.00
FULL_COVERAGE_EPSILON = 1e-9
CONTEXT_RADIUS_CHARS = 30
NORMALIZATION = (
    "NFKC/lower; 공백·쉼표·문장부호 제거; 숫자 항목은 아라비아 숫자와 "
    "한글 한 자리 수사를 통일; 금액은 원 단위 정수로 통일"
)

CAUSE_ASR_ERROR = "STT 오인식으로 탐지 못함"
CAUSE_DETECTION_MISS = "STT는 맞았지만 탐지 못함"
CAUSE_TIME_ALIGNMENT = "탐지했지만 시각 어긋남"
CAUSE_PARTIAL_REDACTION = "일부만 지움"
CAUSE_EVAL_RESTORATION = "평가 STT 복원"
CAUSES = (
    CAUSE_ASR_ERROR,
    CAUSE_DETECTION_MISS,
    CAUSE_TIME_ALIGNMENT,
    CAUSE_PARTIAL_REDACTION,
    CAUSE_EVAL_RESTORATION,
)

CATEGORY_KO = {
    "personal_info": "개인정보",
    "unique_id": "고유식별정보",
    "credit_info": "개인신용정보",
    "medical": "병력정보",
}

ITEM_FIELDS = [
    "run",
    "condition",
    "dialogue_id",
    "item_id",
    "category",
    "subtype",
    "gold_surface",
    "pipeline_asr_context",
    "leak_type",
    "cause",
    "overlap_ratio",
    "detail",
]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: JSON object가 아닙니다.")
    return value


def _read_raw(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: JSON 파싱 실패") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: JSON object가 아닙니다.")
            rows.append(row)
    return rows


@dataclass(frozen=True)
class RunData:
    path: Path
    manifest: dict[str, Any]
    records: dict[tuple[str, str], dict[str, Any]]
    llm_enabled: bool
    dialogues: dict[str, Any]


def _run_is_llm(manifest: dict[str, Any]) -> bool:
    config = manifest.get("config") or {}
    detection = config.get("detection") if isinstance(config, dict) else {}
    llm = detection.get("llm") if isinstance(detection, dict) else {}
    return bool(llm.get("enabled", False)) if isinstance(llm, dict) else False


def _dialogue_count(manifest: dict[str, Any], records: Iterable[dict[str, Any]], split: str) -> int:
    actual = manifest.get("actual_data")
    if isinstance(actual, dict):
        value = actual.get(f"n_{split}")
        if isinstance(value, int) and value > 0:
            return value
    config = manifest.get("config") or {}
    data = config.get("data") if isinstance(config, dict) else {}
    if isinstance(data, dict):
        value = data.get(f"n_{split}")
        if isinstance(value, int) and value > 0:
            return value
    ids = [str(row.get("dialogue_id", "")) for row in records if row.get("split") == split]
    indices = []
    for dialogue_id in ids:
        match = re.search(r"_(\d+)$", dialogue_id)
        if match:
            indices.append(int(match.group(1)))
    return max(indices, default=-1) + 1


def load_run(path_value: str | Path, split: str) -> RunData:
    path = Path(path_value)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    if not path.is_dir():
        raise ValueError(f"run 디렉터리가 없습니다: {path}")
    manifest = _read_json(path / "manifest.json")
    rows = _read_raw(path / "raw.jsonl")
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("split", "")), str(row.get("dialogue_id", "")))
        condition = str(row.get("condition", ""))
        if key[0] != split or not key[1] or not condition:
            continue
        full_key = (key[1], condition)
        if full_key in records:
            raise ValueError(f"{path}: 중복 raw 레코드 {full_key}")
        records[full_key] = row

    count = _dialogue_count(manifest, rows, split)
    if count <= 0:
        raise ValueError(f"{path}: {split} 대화 수를 확인할 수 없습니다.")
    generated = generate_split(split, count, int(manifest.get("seed", 0)))
    dialogues = {dialogue.dialogue_id: dialogue for dialogue in generated}
    missing = sorted({dialogue_id for dialogue_id, _ in records} - set(dialogues))
    if missing:
        raise ValueError(f"{path}: 대본 복원 실패: {missing[:3]}")
    return RunData(
        path=path,
        manifest=manifest,
        records=records,
        llm_enabled=_run_is_llm(manifest),
        dialogues=dialogues,
    )


def _compact_text(text: str) -> str:
    """정규화에서 공백·쉼표·문장부호를 제거한 텍스트."""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in text if ch.isalnum() or "가" <= ch <= "힣")


def normalize_text(text: str, *, is_number: bool = False, subtype: str = "") -> str:
    """비교용 정규화 문자열.

    문자 항목은 ``normalize_ko``와 같이 비교하고, 숫자/금액 항목은 금액 표현을
    원 단위 정수로 바꾼 뒤 숫자열을 보존한다. 금액의 정확한 포함 여부는
    ``contains_gold``가 amount parser와 digit-run을 함께 사용해 판정한다.
    """
    compact = _compact_text(text)
    if not is_number:
        return compact
    if subtype in {"amount", "premium", "payout"}:
        matches = iter_amount_matches(compact)
        if matches:
            pieces: list[str] = []
            cursor = 0
            for match in matches:
                pieces.append(compact[cursor:match.start])
                pieces.append(str(match.value))
                cursor = match.end
            pieces.append(compact[cursor:])
            compact = "".join(pieces)
    return compact


def _gold_number_in_text(gold: dict[str, Any], text: str) -> bool:
    canonical = str(gold.get("canonical", ""))
    if not canonical or not text:
        return False
    subtype = str(gold.get("subtype", ""))
    compact = _compact_text(text)
    if subtype in {"amount", "premium", "payout"}:
        for source in (text, compact):
            for match in iter_amount_matches(source):
                if str(match.value) == canonical:
                    return True
    min_digits = max(3, min(len(canonical), 8))
    return any(run.digits == canonical for run in extract_digit_runs(text, min_digits=min_digits))


def contains_gold(gold: dict[str, Any], text: str | None) -> bool:
    """정규화된 pipeline ASR에 gold 원문(동등한 숫자 표현)이 있는가."""
    if not text:
        return False
    if bool(gold.get("is_number")):
        return _gold_number_in_text(gold, text)
    needle = normalize_text(str(gold.get("surface", "")))
    return bool(needle) and needle in normalize_text(text)


def _span_contains_gold(gold: dict[str, Any], span_text: str) -> bool:
    if bool(gold.get("is_number")):
        return _gold_number_in_text(gold, span_text)
    needle = normalize_text(str(gold.get("surface", "")))
    return bool(needle) and normalize_text(span_text) == needle


def _time_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def coverage_ratio(gold_start: float, gold_end: float, intervals: Iterable[dict[str, Any]]) -> float:
    """interval 합집합이 gold 구간을 덮는 비율(0~1)."""
    duration = max(0.0, float(gold_end) - float(gold_start))
    if duration <= 0:
        return 0.0
    overlaps = []
    for interval in intervals:
        try:
            start = float(interval["start"])
            end = float(interval["end"])
        except (KeyError, TypeError, ValueError):
            continue
        amount = _time_overlap(start, end, float(gold_start), float(gold_end))
        if amount > 0:
            overlaps.append((
                max(start, float(gold_start)),
                min(end, float(gold_end)),
            ))
    overlaps.sort()
    total = 0.0
    current_start = current_end = None
    for start, end in overlaps:
        if current_start is None:
            current_start, current_end = start, end
        elif start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    if current_start is not None:
        total += current_end - current_start
    return min(1.0, max(0.0, total / duration))


def _has_time_overlapping_detection(
    gold_start: float, gold_end: float, detection_spans: Iterable[dict[str, Any]]
) -> bool:
    for span in detection_spans:
        try:
            start = float(span["time_start"])
            end = float(span["time_end"])
        except (KeyError, TypeError, ValueError):
            continue
        if _time_overlap(start, end, float(gold_start), float(gold_end)) > 0:
            return True
    return False


def _detected_by_text(gold: dict[str, Any], detection_spans: Iterable[dict[str, Any]]) -> bool:
    return any(_span_contains_gold(gold, str(span.get("text", ""))) for span in detection_spans)


def classify_leak_cause(
    gold: dict[str, Any],
    detection_spans: Iterable[dict[str, Any]],
    intervals: Iterable[dict[str, Any]],
    pipeline_asr_text: str | None,
) -> tuple[str, float, dict[str, bool]]:
    """한 leak 항목을 사용자 지정 5분류 중 하나로 판정한다.

    반환값은 ``(cause, overlap_ratio, diagnostic_flags)``이다. ``gold``는
    surface/canonical/is_number/subtype/time_start/time_end를 가진 dict다.
    """
    gold_start = float(gold["time_start"])
    gold_end = float(gold["time_end"])
    detections = list(detection_spans)
    redactions = list(intervals)
    ratio = coverage_ratio(gold_start, gold_end, redactions)
    detected_by_text = _detected_by_text(gold, detections)
    detection_time_overlap = _has_time_overlapping_detection(gold_start, gold_end, detections)
    pipeline_contains = contains_gold(gold, pipeline_asr_text)

    if ratio + FULL_COVERAGE_EPSILON >= FULL_COVERAGE_THRESHOLD:
        cause = CAUSE_EVAL_RESTORATION
    elif detected_by_text and ratio < OVERLAP_THRESHOLD:
        cause = CAUSE_TIME_ALIGNMENT
    elif ratio >= OVERLAP_THRESHOLD:
        cause = CAUSE_PARTIAL_REDACTION
    elif not detection_time_overlap:
        cause = CAUSE_DETECTION_MISS if pipeline_contains else CAUSE_ASR_ERROR
    elif pipeline_contains:
        # 비정상적인 오탐 span이 시간상 걸친 경우에도 "탐지 못함"보다
        # pipeline 인식 여부를 보존해 두 분류 중 하나로 귀결시킨다.
        cause = CAUSE_DETECTION_MISS
    else:
        cause = CAUSE_ASR_ERROR
    return cause, ratio, {
        "detected_by_text": detected_by_text,
        "detection_time_overlap": detection_time_overlap,
        "pipeline_contains": pipeline_contains,
    }


def _source_gold(dialogue: Any, item_id: str) -> Any:
    for gold in dialogue.gold:
        if gold.item_id == item_id:
            return gold
    raise ValueError(f"{dialogue.dialogue_id}: 생성 대본에 {item_id}가 없습니다.")


def _raw_gold_span(record: dict[str, Any], item_id: str) -> dict[str, Any]:
    for span in record.get("gold_spans") or []:
        if str(span.get("item_id")) == item_id:
            return span
    raise ValueError(f"{record.get('dialogue_id')}/{record.get('condition')}: gold span {item_id} 없음")


def _source_offset(dialogue: Any, gold: Any) -> tuple[str, int]:
    pieces = []
    offset = 0
    target = 0
    for index, turn in enumerate(dialogue.turns):
        if index:
            pieces.append(" ")
            offset += 1
        if turn.turn_id == gold.turn_id:
            target = offset + gold.char_start
        pieces.append(turn.text)
        offset += len(turn.text)
    return "".join(pieces), target


def _find_number_position(text: str, gold: dict[str, Any]) -> tuple[int, int] | None:
    canonical = str(gold.get("canonical", ""))
    subtype = str(gold.get("subtype", ""))
    for source in (text, _compact_text(text)):
        if subtype in {"amount", "premium", "payout"}:
            for match in iter_amount_matches(source):
                if str(match.value) == canonical:
                    return match.start, match.end
        min_digits = max(3, min(len(canonical), 8))
        for run in extract_digit_runs(source, min_digits=min_digits):
            if run.digits == canonical:
                return run.start, run.end
    return None


def pipeline_context(
    pipeline_text: str | None,
    gold: dict[str, Any],
    *,
    source_text: str = "",
    source_offset: int = 0,
) -> str:
    """pipeline ASR에서 매칭점 전후 30자를 남긴다.

    정규화로 위치를 찾지 못한 오인식은 source gold 위치를 전체 길이에
    비례시켜 근사 창을 남기고 ``[정규화 매칭 없음]``을 표시한다.
    """
    if not pipeline_text:
        return "[pipeline ASR 없음]"
    if bool(gold.get("is_number")):
        position = _find_number_position(pipeline_text, gold)
    else:
        normalized_text = normalize_text(pipeline_text)
        normalized_gold = normalize_text(str(gold.get("surface", "")))
        position = None
        if normalized_gold:
            start = normalized_text.find(normalized_gold)
            if start >= 0:
                # 문장부호 제거로 인해 원문 위치와 정규화 위치가 다를 수 있어
                # 문맥 용도로만 비례 위치를 사용한다.
                ratio = start / max(1, len(normalized_text))
                raw_start = int(ratio * len(pipeline_text))
                position = (raw_start, min(len(pipeline_text), raw_start + len(str(gold.get("surface", "")))))
    approximate = False
    if position is None:
        approximate = True
        if source_text:
            position_ratio = source_offset / max(1, len(source_text))
            start = int(position_ratio * len(pipeline_text))
        else:
            start = 0
        position = (start, min(len(pipeline_text), start + len(str(gold.get("surface", "")))))
    start, end = position
    left = max(0, start - CONTEXT_RADIUS_CHARS)
    right = min(len(pipeline_text), end + CONTEXT_RADIUS_CHARS)
    prefix = "[정규화 매칭 없음] " if approximate else ""
    return prefix + pipeline_text[left:right]


def _item_gold_dict(gold: Any, raw_span: dict[str, Any]) -> dict[str, Any]:
    return {
        "item_id": gold.item_id,
        "surface": gold.surface,
        "canonical": gold.canonical,
        "is_number": bool(gold.is_number),
        "subtype": gold.subtype,
        "time_start": float(raw_span["time_start"]),
        "time_end": float(raw_span["time_end"]),
    }


def analyze_runs(
    run_dirs: list[str | Path],
    split: str,
    conditions: list[str],
    out_dir: str | Path,
) -> dict[str, Any]:
    runs = [load_run(path, split) for path in run_dirs]
    all_rows: list[dict[str, Any]] = []
    for run in runs:
        for condition in conditions:
            record_items = sorted(
                (
                    row for (dialogue_id, row_condition), row in run.records.items()
                    if row_condition == condition
                ),
                key=lambda row: str(row.get("dialogue_id", "")),
            )
            if not record_items:
                raise ValueError(f"{run.path}: {split}/{condition} 레코드가 없습니다.")
            for record in record_items:
                dialogue_id = str(record["dialogue_id"])
                dialogue = run.dialogues[dialogue_id]
                generated_by_id = {gold.item_id: gold for gold in dialogue.gold}
                leak_by_id = {
                    str(leak.get("item_id")): leak
                    for leak in record.get("leaks") or []
                    if str(leak.get("leak_type", "none")) != "none"
                }
                for item_id, leak in sorted(leak_by_id.items()):
                    generated_gold = generated_by_id.get(item_id)
                    if generated_gold is None:
                        raise ValueError(f"{dialogue_id}: {item_id} 대본 gold 없음")
                    raw_span = _raw_gold_span(record, item_id)
                    gold = _item_gold_dict(generated_gold, raw_span)
                    cause, ratio, flags = classify_leak_cause(
                        gold,
                        record.get("detection_spans") or [],
                        record.get("intervals") or [],
                        record.get("pipeline_asr_text"),
                    )
                    source_text, source_offset = _source_offset(dialogue, generated_gold)
                    context = pipeline_context(
                        record.get("pipeline_asr_text"),
                        gold,
                        source_text=source_text,
                        source_offset=source_offset,
                    )
                    detail = (
                        f"text_detected={str(flags['detected_by_text']).lower()}; "
                        f"detection_time_overlap={str(flags['detection_time_overlap']).lower()}; "
                        f"pipeline_gold={str(flags['pipeline_contains']).lower()}; "
                        f"coverage={ratio:.6f}"
                    )
                    all_rows.append({
                        "run": run.path.name,
                        "condition": condition,
                        "dialogue_id": dialogue_id,
                        "item_id": item_id,
                        "category": CATEGORY_KO.get(str(leak.get("category", generated_gold.category.value)), str(leak.get("category", ""))),
                        "subtype": str(leak.get("subtype", generated_gold.subtype)),
                        "gold_surface": generated_gold.surface,
                        "pipeline_asr_context": context,
                        "leak_type": str(leak.get("leak_type")),
                        "cause": cause,
                        "overlap_ratio": f"{ratio:.6f}",
                        "detail": detail,
                    })

    validate_l1_against_doc(runs, all_rows, split=split, conditions=conditions)
    out = Path(out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "leak_items.csv", all_rows, ITEM_FIELDS)
    summary = build_summaries(all_rows, runs, conditions)
    write_csv(out / "summary_run_condition.csv", summary["run_condition"], [
        "run", "condition", "cause", "count", "total_leaks", "ratio",
    ])
    write_csv(out / "summary_category_cause_llm_C.csv", summary["category_cause"], [
        "run", "condition", "category", "cause", "count", "category_leaks", "ratio",
    ])
    write_csv(out / "summary_subtype_llm_C.csv", summary["subtype"], [
        "run", "condition", "category", "subtype", "count", "subtype_leaks", "ratio",
    ])
    write_csv(out / "transition_items.csv", summary["transition_items"], [
        "condition", "dialogue_id", "item_id", "category", "subtype", "status", "cause",
        "rule_leak_type", "llm_leak_type", "gold_surface",
    ])
    write_csv(out / "summary_transition_cause.csv", summary["transition"], [
        "status", "cause", "count", "status_total", "ratio",
    ])
    metadata = {
        "split": split,
        "conditions": conditions,
        "normalization": NORMALIZATION,
        "overlap_threshold": OVERLAP_THRESHOLD,
        "full_coverage_threshold": FULL_COVERAGE_THRESHOLD,
        "context_radius_chars": CONTEXT_RADIUS_CHARS,
        "runs": [run.path.name for run in runs],
        "rule_run": next((run.path.name for run in runs if not run.llm_enabled), None),
        "llm_run": next((run.path.name for run in runs if run.llm_enabled), None),
        "n_leak_items": len(all_rows),
    }
    (out / "analysis_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "rows": all_rows,
        "summaries": summary,
        "metadata": metadata,
        "out": out,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def _ratio(count: int, total: int) -> str:
    return f"{count / total:.6f}" if total else "0.000000"


def build_summaries(
    rows: list[dict[str, Any]], runs: list[RunData], conditions: list[str]
) -> dict[str, list[dict[str, Any]]]:
    run_condition: list[dict[str, Any]] = []
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["run"], row["condition"])].append(row)
    for run in runs:
        for condition in conditions:
            items = grouped[(run.path.name, condition)]
            counts = Counter(row["cause"] for row in items)
            total = len(items)
            for cause in CAUSES:
                run_condition.append({
                    "run": run.path.name,
                    "condition": condition,
                    "cause": cause,
                    "count": counts[cause],
                    "total_leaks": total,
                    "ratio": _ratio(counts[cause], total),
                })

    llm_runs = [run for run in runs if run.llm_enabled]
    if len(llm_runs) != 1:
        raise ValueError("범주×원인 및 전이 표를 만들려면 LLM run이 정확히 1개 필요합니다.")
    llm_name = llm_runs[0].path.name
    llm_rows = [row for row in rows if row["run"] == llm_name and row["condition"] == "C"]
    category_cause: list[dict[str, Any]] = []
    by_category = defaultdict(list)
    for row in llm_rows:
        by_category[row["category"]].append(row)
    category_order = ("개인정보", "고유식별정보", "개인신용정보", "병력정보")
    for category in category_order:
        items = by_category[category]
        counts = Counter(row["cause"] for row in items)
        total = len(items)
        for cause in CAUSES:
            category_cause.append({
                "run": llm_name,
                "condition": "C",
                "category": category,
                "cause": cause,
                "count": counts[cause],
                "category_leaks": total,
                "ratio": _ratio(counts[cause], total),
            })

    subtype_cause = Counter((row["category"], row["subtype"]) for row in llm_rows)
    subtype: list[dict[str, Any]] = []
    by_subtype = defaultdict(list)
    for row in llm_rows:
        by_subtype[(row["category"], row["subtype"])].append(row)
    for category, subtype_name in sorted(
        subtype_cause, key=lambda key: (-subtype_cause[key], key[0], key[1])
    ):
        items = by_subtype[(category, subtype_name)]
        subtype.append({
            "run": llm_name,
            "condition": "C",
            "category": category,
            "subtype": subtype_name,
            "count": len(items),
            "subtype_leaks": len(items),
            "ratio": _ratio(len(items), len(llm_rows)),
        })

    rule_runs = [run for run in runs if not run.llm_enabled]
    if len(rule_runs) != 1:
        raise ValueError("전이 표를 만들려면 규칙 run이 정확히 1개 필요합니다.")
    rule_name = rule_runs[0].path.name
    rule_items = {
        (row["condition"], row["dialogue_id"], row["item_id"]): row
        for row in rows if row["run"] == rule_name
    }
    llm_items = {
        (row["condition"], row["dialogue_id"], row["item_id"]): row
        for row in rows if row["run"] == llm_name
    }
    # 누출이 아닌 항목도 비교해야 하므로 raw leak 목록을 보충한다.
    all_keys = set()
    for run in (rule_runs[0], llm_runs[0]):
        recs = [
            row for (dialogue_id, condition), row in run.records.items()
            if condition in conditions
        ]
        for record in recs:
            all_keys.update(
                (str(record["condition"]), str(record["dialogue_id"]), str(leak["item_id"]))
                for leak in record.get("leaks") or []
            )
    def raw_item(run: RunData, key: tuple[str, str, str]) -> dict[str, Any] | None:
        record = run.records.get((key[1], key[0]))
        if record is None:
            return None
        return next((leak for leak in record.get("leaks") or [] if str(leak.get("item_id")) == key[2]), None)

    transition_items: list[dict[str, Any]] = []
    for key in sorted(all_keys):
        rule_leak = raw_item(rule_runs[0], key)
        llm_leak = raw_item(llm_runs[0], key)
        rule_is_leak = bool(rule_leak and str(rule_leak.get("leak_type", "none")) != "none")
        llm_is_leak = bool(llm_leak and str(llm_leak.get("leak_type", "none")) != "none")
        if rule_is_leak and not llm_is_leak:
            status = "rule_leak_llm_blocked"
            cause = rule_items.get(key, {}).get("cause", "")
        elif not rule_is_leak and llm_is_leak:
            status = "llm_only_leak"
            cause = llm_items.get(key, {}).get("cause", "")
        else:
            continue
        row = rule_items.get(key) or llm_items.get(key) or {}
        transition_items.append({
            "condition": key[0],
            "dialogue_id": key[1],
            "item_id": key[2],
            "category": row.get("category", ""),
            "subtype": row.get("subtype", ""),
            "status": status,
            "cause": cause,
            "rule_leak_type": (rule_leak or {}).get("leak_type", "none"),
            "llm_leak_type": (llm_leak or {}).get("leak_type", "none"),
            "gold_surface": row.get("gold_surface", ""),
        })
    transition: list[dict[str, Any]] = []
    for status in ("rule_leak_llm_blocked", "llm_only_leak"):
        items = [row for row in transition_items if row["status"] == status]
        counts = Counter(row["cause"] for row in items)
        total = len(items)
        for cause in CAUSES:
            transition.append({
                "status": status,
                "cause": cause,
                "count": counts[cause],
                "status_total": total,
                "ratio": _ratio(counts[cause], total),
            })
    return {
        "run_condition": run_condition,
        "category_cause": category_cause,
        "subtype": subtype,
        "transition_items": transition_items,
        "transition": transition,
    }


def _doc_l1_values(path: Path) -> dict[str, tuple[float, float]]:
    """본실행_기록.md의 C/D1/D2/D1_LN L1 (Rule, LLM)을 읽는다."""
    values: dict[str, tuple[float, float]] = {}
    pattern = re.compile(
        r"^\|\s*(C|D1|D2|D1_LN)\s*\|\s*L1\s*\|\s*"
        r"([0-9.]+)\s*\|\s*([0-9.]+)\s*\|"
    )
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            match = pattern.match(line)
            if match:
                values[match.group(1)] = (float(match.group(2)), float(match.group(3)))
    return values


def validate_l1_against_doc(
    runs: list[RunData],
    rows: list[dict[str, Any]],
    *,
    split: str,
    conditions: list[str],
) -> None:
    if split != "test":
        return
    doc_path = ROOT / "docs" / "본실행_기록.md"
    if not doc_path.is_file():
        raise ValueError(f"검산 문서가 없습니다: {doc_path}")
    doc_values = _doc_l1_values(doc_path)
    if any(condition not in doc_values for condition in conditions):
        raise ValueError("docs/본실행_기록.md에서 요청 조건의 L1을 모두 찾지 못했습니다.")
    for run in runs:
        selected = [
            row for row in rows
            if row["run"] == run.path.name
        ]
        for condition in conditions:
            actual_rows = [row for row in selected if row["condition"] == condition]
            actual_count = len(actual_rows)
            gold_count = sum(
                int(record.get("n_gold", 0))
                for (dialogue_id, row_condition), record in run.records.items()
                if row_condition == condition
            )
            actual_ratio = actual_count / gold_count if gold_count else 0.0
            expected_ratio = doc_values[condition][1 if run.llm_enabled else 0]
            expected_count = round(expected_ratio * gold_count)
            if actual_count != expected_count or not math.isclose(
                actual_ratio, expected_ratio, abs_tol=0.0001
            ):
                label = "LLM" if run.llm_enabled else "Rule"
                raise ValueError(
                    f"L1 검산 실패: {label}/{condition}: "
                    f"분석 {actual_count}/{gold_count} ({actual_ratio:.6f}), "
                    f"문서 {expected_ratio:.4f} (예상 {expected_count}건)"
                )


def _print_tables(result: dict[str, Any]) -> None:
    print(f"출력: {result['out']}")
    print("\n[run × 조건별 원인 건수/비율]")
    print("run,condition,cause,count,total_leaks,ratio")
    for row in result["summaries"]["run_condition"]:
        if int(row["count"]):
            print(",".join(str(row[field]) for field in ("run", "condition", "cause", "count", "total_leaks", "ratio")))
    print("\n[범주 × 원인: LLM C]")
    print("category,cause,count,category_leaks,ratio")
    for row in result["summaries"]["category_cause"]:
        if int(row["count"]):
            print(",".join(str(row[field]) for field in ("category", "cause", "count", "category_leaks", "ratio")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True, help="입력 run 디렉터리 (반복 지정)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--conditions", nargs="+", default=["C", "D1", "D2", "D1_LN"])
    parser.add_argument("--out", default="runs/leak_analysis")
    args = parser.parse_args(argv)
    result = analyze_runs(args.run_dir, args.split, args.conditions, args.out)
    _print_tables(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
