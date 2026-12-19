"""실행 산출물의 D1/D2 순서 효과와 E1 원인 분해 분석."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


CAUSES = ("asr_error", "detection_miss", "time_alignment_error", "other")
METRICS = ("l1", "l1_full", "l1_partial", "r1", "o1", "u1", "u2_acc",
           "s1_ignorant_eer", "s1_lazy_informed_eer", "s1_semi_informed_eer")


def _read_metrics(run_dir: Path) -> dict[str, dict[str, str]]:
    with (run_dir / "metrics.csv").open("r", encoding="utf-8-sig", newline="") as f:
        return {row["condition"]: row for row in csv.DictReader(f)}


def aggregate_e1(records: list[dict], conditions: list[str] | None = None) -> dict[str, dict[str, dict[str, int | float]]]:
    """조건·4분류별 누출 원인 건수와 비율을 집계한다."""
    selected = set(conditions) if conditions else None
    counts: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {cause: 0 for cause in CAUSES})
    )
    for record in records:
        if record.get("split") != "test" or record.get("error") is not None:
            continue
        condition = record.get("condition")
        if selected is not None and condition not in selected:
            continue
        for leak in record.get("leaks") or []:
            cause = leak.get("cause")
            category = leak.get("category", "unknown")
            if cause in CAUSES:
                counts[condition][category][cause] += 1
    out: dict[str, dict[str, dict[str, int | float]]] = {}
    for condition, categories in counts.items():
        out[condition] = {}
        for category, values in categories.items():
            total = sum(values.values())
            out[condition][category] = {
                **values,
                **{f"{cause}_rate": values[cause] / total if total else float("nan") for cause in CAUSES},
                "total": total,
            }
    return out


def _fmt(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if isinstance(value, (float, int)):
        return f"{value:.4f}" if isinstance(value, float) else str(value)
    return str(value)


def make_analysis_report(run_dir: str | Path) -> str:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg = manifest.get("config") or {}
    conditions = list(cfg.get("conditions") or [])
    metrics = _read_metrics(run_dir)
    records = [
        json.loads(line)
        for line in (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lines = [
        f"# D1/D2 순서 효과·E1 누출 원인 분석 — `{manifest.get('run_id', run_dir.name)}`",
        "",
        "> 이 분석은 공개·합성 자료 또는 공개 데이터셋 실행 산출물의 기술적 요약이며, "
        "처리는 재식별 위험 감소를 목표로 한다.",
        "",
        "## 1. D1 vs D2 순서 효과",
        "",
        "| 조건 | L1 | L1 전면 | L1 부분 | R1 | O1 | U1 | U2 | S1 ignorant | S1 lazy | S1 semi |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order_conditions = [c for c in ("D1", "D2", "D1_LN", "D2_LN") if c in conditions]
    if not order_conditions:
        lines.append("| — | 조건 없음 | — | — | — | — | — | — | — | — | — |")
    else:
        for condition in order_conditions:
            row = metrics.get(condition, {})
            lines.append("| " + " | ".join([condition] + [_fmt(float(row[x]) if row.get(x) else None)
                                                              for x in METRICS]) + " |")
    lines.extend(["", "### D1−D2 차이", "", "| 비교 | 지표 | D1 | D2 | D1−D2 |", "|---|---|---:|---:|---:|"])
    for left, right in (("D1", "D2"), ("D1_LN", "D2_LN")):
        if left not in metrics or right not in metrics:
            continue
        for metric in ("l1", "r1", "o1", "u1", "s1_semi_informed_eer"):
            def val(c):
                try:
                    return float(metrics[c].get(metric, ""))
                except (TypeError, ValueError):
                    return float("nan")
            a, b = val(left), val(right)
            lines.append(f"| {left} vs {right} | {metric} | {_fmt(a)} | {_fmt(b)} | {_fmt(a - b) if not (math.isnan(a) or math.isnan(b)) else '—'} |")
    lines.extend([
        "",
        "D1과 D2의 표는 처리 순서에 따른 관찰값의 차이를 보여주는 기술통계다. "
        "차이의 원인을 VC가 ASR·탐지 경계를 변화시켰다고 단정할 수 없으며, "
        "E1 원인 분포와 신뢰구간 범위 안에서만 제한적으로 해석한다.",
        "",
        "## 2. E1 누출 원인 분해",
        "",
        "| 조건 | 4분류 | 전체 | ASR 오류 | 탐지 누락 | 시간 정렬 오차 | 기타 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    e1 = aggregate_e1(records, conditions)
    for condition in conditions:
        for category, values in sorted(e1.get(condition, {}).items()):
            total = int(values["total"])
            cells = [f"{values[cause]} ({_fmt(float(values[f'{cause}_rate']))})" for cause in CAUSES]
            lines.append(f"| {condition} | {category} | {total} | " + " | ".join(cells) + " |")
    if not any(e1.values()):
        lines.append("| — | 해당 없음(gold 없음 또는 누출 없음) | 0 | — | — | — | — |")
    lines.extend([
        "",
        "### 처리 규칙과 한계",
        "",
        "- E1은 `raw.jsonl`의 누출 항목별 `cause`와 4분류를 그대로 집계했다.",
        "- 전체 누출 건수가 0이면 비율은 `—`로 표시한다. gold가 없는 데이터셋은 L1/R1/E1/O1/U1을 해당 없음으로 해석한다.",
        "- 관찰된 원인 비율은 해당 실행의 표본 범위 안의 기술통계이며, 원인에 대한 인과 결론이나 실제 음성 성능 추정이 아니다.",
    ])
    return "\n".join(lines) + "\n"


__all__ = ["aggregate_e1", "make_analysis_report"]
