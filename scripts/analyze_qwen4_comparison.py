"""완료된 qwen4 main run의 독립 비교·감사 산출기.

입력 run은 읽기 전용으로 열고, 결과 JSON만 --out 아래에 쓴다.
L1/O1/U1은 raw.jsonl에서 재계산하고, paired CI는 test 대화 24개를
대화 단위로 1,000회 재표집한다. 기존 문서의 gemma−rule C L1 CI를
재현하도록 seed=13을 고정한다.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from analyze_leak_causes import (
    _item_gold_dict,
    _raw_gold_span,
    classify_leak_cause,
    coverage_ratio,
    load_run,
)


ROOT = Path(__file__).resolve().parent.parent
RUN_NAMES = {
    "rule": "main_cpu_rule_v1",
    "gemma": "main_cpu_llm_v1",
    "qwen4": "main_cpu_llm_qwen4_v1",
}
CONDITIONS = ("C", "D1", "D2", "D1_LN")
CATEGORIES = (
    ("credit_info", "개인신용정보"),
    ("medical", "병력정보"),
    ("personal_info", "개인정보"),
    ("unique_id", "고유식별정보"),
)
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 13


def read_raw(run_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def records_by_key(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    out = {}
    for row in rows:
        key = (str(row["split"]), str(row["dialogue_id"]), str(row["condition"]))
        if key in out:
            raise ValueError(f"중복 raw key: {key}")
        out[key] = row
    return out


def test_records(rows: list[dict[str, Any]], condition: str) -> list[dict[str, Any]]:
    return sorted(
        [r for r in rows if r.get("split") == "test" and r.get("condition") == condition],
        key=lambda r: str(r["dialogue_id"]),
    )


def raw_metrics(rows: list[dict[str, Any]], condition: str) -> dict[str, float | int]:
    records = test_records(rows, condition)
    n_gold = sum(int(r.get("n_gold", 0)) for r in records)
    leaks = sum(
        1
        for r in records
        for leak in r.get("leaks", [])
        if leak.get("leak_type") != "none"
    )
    over = sum(float(r.get("over_redaction_s", 0.0)) for r in records)
    non_target = sum(float(r.get("non_target_s", 0.0)) for r in records)
    cer_errors = sum(int(r.get("cer_errors", 0)) for r in records)
    cer_ref_len = sum(int(r.get("cer_ref_len", 0)) for r in records)
    return {
        "n_dialogues": len(records),
        "n_gold": n_gold,
        "l1": leaks / n_gold if n_gold else 0.0,
        "o1": over / non_target if non_target else 0.0,
        "u1": cer_errors / max(1, cer_ref_len),
    }


def csv_metrics(run_dir: Path) -> dict[str, dict[str, float | int]]:
    with (run_dir / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        return {
            row["condition"]: {
                "n_dialogues": int(row["n_dialogues"]),
                "n_gold": int(row["n_gold"]),
                "l1": float(row["l1"]),
                "o1": float(row["o1"]),
                "u1": float(row["u1"]),
            }
            for row in csv.DictReader(handle)
        }


def bootstrap_diff(
    left: dict[str, float],
    right: dict[str, float],
    *,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int]:
    # Preserve raw.jsonl dialogue order. This is the order used by the
    # previously recorded gemma−rule analysis and therefore fixes the exact
    # seeded bootstrap realization, not just its distribution.
    keys = [key for key in left if key in right]
    if len(keys) != 24:
        raise ValueError(f"paired test dialogue 수가 24가 아님: {len(keys)}")
    values = np.asarray([left[key] - right[key] for key in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), size=(n_boot, len(values)))]
    means = sampled.mean(axis=1)
    return {
        "n_dialogues": len(values),
        "n_boot": n_boot,
        "seed": seed,
        "estimate": float(values.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
    }


def console_audit(run_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not (run_dir / "console.log").is_file():
        return {"console_records": None, "missing": True, "mismatches": []}
    pattern = re.compile(
        r"^\[(train|test)\]\s+(\S+)\s+(\S+):\s+"
        r"L1=(\d+)/(\d+)\s+R1=(\d+)/(\d+)\s+O1=([0-9.]+)\s+U1=([0-9.]+)$"
    )
    raw = records_by_key(rows)
    seen = 0
    mismatches: list[dict[str, Any]] = []
    for line in (run_dir / "console.log").read_text(
        encoding="utf-8", errors="replace"
    ).splitlines():
        match = pattern.match(line)
        if not match:
            continue
        seen += 1
        split, dialogue_id, condition = match.group(1), match.group(2), match.group(3)
        record = raw[(split, dialogue_id, condition)]
        expected = {
            "l1_num": int(record["n_leak_full"]) + int(record["n_leak_partial"]),
            "n_gold": int(record["n_gold"]),
            "r1": int(record["r1_matched"]),
            "o1": float(record["o1"]),
            "u1": float(record["u1"]),
        }
        actual = {
            "l1_num": int(match.group(4)),
            "n_gold": int(match.group(5)),
            "r1": int(match.group(6)),
            "o1": float(match.group(8)),
            "u1": float(match.group(9)),
        }
        if (
            actual["l1_num"] != expected["l1_num"]
            or actual["n_gold"] != expected["n_gold"]
            or actual["r1"] != expected["r1"]
            or abs(actual["o1"] - expected["o1"]) > 0.00051
            or abs(actual["u1"] - expected["u1"]) > 0.00051
        ):
            mismatches.append({
                "key": [split, dialogue_id, condition],
                "expected": expected,
                "actual": actual,
            })
    return {"console_records": seen, "mismatches": mismatches}


def consistency_audit(
    raw_values: dict[str, dict[str, dict[str, float | int]]],
    csv_values: dict[str, dict[str, dict[str, float | int]]],
    console_values: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    for role in RUN_NAMES:
        for condition in CONDITIONS:
            raw = raw_values[role][condition]
            saved = csv_values[role][condition]
            for field in ("n_dialogues", "n_gold"):
                if raw[field] != saved[field]:
                    mismatches.append({"role": role, "condition": condition, "field": field,
                                       "raw": raw[field], "metrics_csv": saved[field]})
            for field in ("l1", "o1", "u1"):
                if abs(float(raw[field]) - float(saved[field])) > 0.000051:
                    mismatches.append({"role": role, "condition": condition, "field": field,
                                       "raw": raw[field], "metrics_csv": saved[field]})
        if console_values[role]["mismatches"]:
            mismatches.extend(
                {"role": role, "source": "console.log", **item}
                for item in console_values[role]["mismatches"]
            )
    return {"ok": not mismatches, "mismatches": mismatches}


def detection_hit(gold: dict[str, Any], spans: list[dict[str, Any]]) -> bool:
    start = float(gold["time_start"])
    end = float(gold["time_end"])
    duration = max(1e-6, end - start)
    for span in spans:
        raw_start = float(span.get("raw_time_start", span.get("time_start", 0.0)))
        raw_end = float(span.get("raw_time_end", span.get("time_end", 0.0)))
        time_start = float(span.get("time_start", 0.0))
        time_end = float(span.get("time_end", 0.0))
        overlap = max(
            min(time_end, end) - max(time_start, start),
            min(raw_end, end) - max(raw_start, start),
        )
        if overlap >= 0.5 * duration:
            return True
    return False


def detection_comparison(
    raw: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, int]]:
    statuses: dict[str, Counter] = {label: Counter() for label, _ in CATEGORIES}
    for condition in CONDITIONS:
        by_role = {
            role: {
                r["dialogue_id"]: r
                for r in test_records(raw[role], condition)
            }
            for role in ("gemma", "qwen4")
        }
        for dialogue_id in by_role["gemma"]:
            gemma = by_role["gemma"][dialogue_id]
            qwen = by_role["qwen4"][dialogue_id]
            qwen_gold = {g["item_id"]: g for g in qwen["gold_spans"]}
            gemma_gold = {g["item_id"]: g for g in gemma["gold_spans"]}
            if set(qwen_gold) != set(gemma_gold):
                raise ValueError(f"gold item mismatch: {condition}/{dialogue_id}")
            for item_id, gold in qwen_gold.items():
                category = str(gold["category"])
                q_hit = detection_hit(gold, qwen["detection_spans"])
                g_hit = detection_hit(gemma_gold[item_id], gemma["detection_spans"])
                if q_hit and not g_hit:
                    status = "qwen_additional_gemma_miss"
                elif not q_hit and g_hit:
                    status = "qwen_only_miss_gemma_additional"
                elif not q_hit and not g_hit:
                    status = "both_miss"
                else:
                    status = "both_hit"
                statuses[category][status] += 1
    return {
        category: {
            "qwen_additional_gemma_miss": counts["qwen_additional_gemma_miss"],
            "qwen_only_miss_gemma_additional": counts["qwen_only_miss_gemma_additional"],
            # These are the same paired cells viewed from the other model.
            "qwen_only_miss": counts["qwen_only_miss_gemma_additional"],
            "gemma_only_miss": counts["qwen_additional_gemma_miss"],
            "both_miss": counts["both_miss"],
            "both_hit": counts["both_hit"],
            "total": sum(counts.values()),
        }
        for category, counts in statuses.items()
    }


def cause_counts(run_dir: Path) -> dict[str, int]:
    data = load_run(run_dir, "test")
    counts: Counter = Counter()
    total = 0
    for (dialogue_id, condition), record in data.records.items():
        if condition != "C":
            continue
        dialogue = data.dialogues[dialogue_id]
        gold_by_id = {gold.item_id: gold for gold in dialogue.gold}
        for leak in record.get("leaks") or []:
            if leak.get("leak_type") == "none":
                continue
            item_id = str(leak["item_id"])
            gold_obj = gold_by_id[item_id]
            gold = _item_gold_dict(gold_obj, _raw_gold_span(record, item_id))
            cause, _ratio, _flags = classify_leak_cause(
                gold,
                record.get("detection_spans") or [],
                record.get("intervals") or [],
                record.get("pipeline_asr_text"),
            )
            counts[cause] += 1
            total += 1
    return {"total": total, **dict(counts)}


def s_condition_qwen(raw: list[dict[str, Any]]) -> dict[str, Any]:
    records = test_records(raw, "S")
    leaks = [
        leak
        for record in records
        for leak in record.get("leaks") or []
        if leak.get("leak_type") != "none"
    ]
    details = []
    for record in records:
        by_id = {
            str(leak.get("item_id")): leak
            for leak in record.get("leaks") or []
            if leak.get("leak_type") != "none"
        }
        gold_by_id = {
            str(span.get("item_id")): span
            for span in record.get("gold_spans") or []
        }
        for item_id, leak in by_id.items():
            gold = gold_by_id[item_id]
            details.append({
                "dialogue_id": record["dialogue_id"],
                "item_id": item_id,
                "leak_type": leak.get("leak_type"),
                "restored_digits": leak.get("restored_digits"),
                "matched_len": leak.get("matched_len"),
                "coverage_ratio": coverage_ratio(
                    float(gold["time_start"]),
                    float(gold["time_end"]),
                    record.get("intervals") or [],
                ),
                "local_hyp_text": leak.get("local_hyp_text"),
                "cause": leak.get("cause"),
            })
    return {
        "n_dialogues": len(records),
        "n_gold": sum(int(r.get("n_gold", 0)) for r in records),
        "leak_count": len(leaks),
        "leaks": details,
    }


def telemetry(run_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in (run_dir / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    durations = [float(row["duration_s"]) for row in rows]
    events = manifest.get("operational_events") or []
    elapsed_s = next(
        (float(str(note).split("=", 1)[1]) for note in manifest.get("notes", [])
         if str(note).startswith("elapsed_s=")),
        None,
    )
    runner_start = next(
        (event["recorded_at"] for event in events if event.get("event") == "runner_start" and not event.get("resume")),
        manifest["created_at"],
    )
    start_dt = datetime.fromisoformat(runner_start)
    end_dt = start_dt + timedelta(seconds=elapsed_s) if elapsed_s is not None else None
    return {
        "calls": len(rows),
        "failures": sum(bool(row.get("failure")) for row in rows),
        "retries": sum(bool(row.get("retry")) or int(row.get("retry_index", 0)) > 0 for row in rows),
        "timeouts": sum(bool(row.get("timed_out")) for row in rows),
        "thinking_responses": sum(bool(row.get("thinking_response")) for row in rows),
        "empty_response_body": sum(row.get("empty_kind") == "response_empty" for row in rows),
        "empty_items": sum(row.get("empty_kind") == "items_empty" for row in rows),
        "duration_mean_s": statistics.mean(durations) if durations else 0.0,
        "duration_median_s": statistics.median(durations) if durations else 0.0,
        "duration_max_s": max(durations) if durations else 0.0,
        "input_tokens_total": sum(int(row.get("input_tokens") or 0) for row in rows),
        "prompt_eval_duration_total_s": sum(float(row.get("prompt_eval_duration_s") or 0.0) for row in rows),
        "start": start_dt.isoformat(),
        "end": end_dt.isoformat() if end_dt else None,
        "elapsed_s": elapsed_s,
        "watcher_restarts": sum(
            "RESTART_STARTED" in line
            for line in (run_dir / "monitor.log").read_text(encoding="utf-8").splitlines()
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/qwen4_analysis")
    args = parser.parse_args(argv)
    run_dirs = {role: ROOT / "runs" / name for role, name in RUN_NAMES.items()}
    raw = {role: read_raw(path) for role, path in run_dirs.items()}
    keys = {
        role: {(r["split"], r["dialogue_id"], r["condition"]) for r in rows}
        for role, rows in raw.items()
    }
    if len(keys["qwen4"]) != 432:
        raise ValueError(f"qwen4 raw 행 수가 432가 아님: {len(keys['qwen4'])}")
    if any(keys[role] != keys["qwen4"] for role in ("rule", "gemma")):
        raise ValueError("세 run의 raw key 집합이 다릅니다.")

    raw_values = {
        role: {condition: raw_metrics(rows, condition) for condition in CONDITIONS}
        for role, rows in raw.items()
    }
    csv_values = {role: csv_metrics(path) for role, path in run_dirs.items()}
    console_values = {
        role: console_audit(run_dirs[role], rows)
        for role, rows in raw.items()
    }
    l1_by_role = {
        role: {
            condition: {
                r["dialogue_id"]: sum(
                    leak.get("leak_type") != "none"
                    for leak in r.get("leaks", [])
                ) / int(r["n_gold"])
                # Keep original raw.jsonl order for the locked seeded
                # bootstrap realization.
                for r in rows
                if r.get("split") == "test" and r.get("condition") == condition
            }
            for condition in CONDITIONS
        }
        for role, rows in raw.items()
    }
    ci = {}
    for condition in CONDITIONS:
        ci[condition] = {
            "qwen4-rule": bootstrap_diff(
                l1_by_role["qwen4"][condition], l1_by_role["rule"][condition],
            ),
            "qwen4-gemma": bootstrap_diff(
                l1_by_role["qwen4"][condition], l1_by_role["gemma"][condition],
            ),
            "gemma-rule": bootstrap_diff(
                l1_by_role["gemma"][condition], l1_by_role["rule"][condition],
            ),
        }

    manifests = {}
    for role, path in run_dirs.items():
        manifest_path = path / "run_manifest.json"
        if not manifest_path.is_file():
            manifest_path = path / "manifest.json"
        manifests[role] = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_consistency = {
        condition: {
            role: {
                "dialogues": raw_values[role][condition]["n_dialogues"],
                "targets": raw_values[role][condition]["n_gold"],
            }
            for role in RUN_NAMES
        }
        for condition in CONDITIONS
    }
    output = {
        "protocol": {
            "conditions": list(CONDITIONS),
            "test_dialogues": 24,
            "targets_per_condition": 314,
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_unit": "dialogue",
        },
        "target_consistency": target_consistency,
        "raw_rows": {role: len(rows) for role, rows in raw.items()},
        "metrics_from_raw": raw_values,
        "metrics_csv": csv_values,
        "consistency_audit": consistency_audit(raw_values, csv_values, console_values),
        "console_audit": console_values,
        "ci_l1": ci,
        "detection_comparison": detection_comparison(raw),
        "cause_c": {
            "gemma": cause_counts(run_dirs["gemma"]),
            "qwen4": cause_counts(run_dirs["qwen4"]),
        },
        "qwen4_S": s_condition_qwen(raw["qwen4"]),
        "telemetry": telemetry(run_dirs["qwen4"], manifests["qwen4"]),
        "qwen4_manifest_checks": {
            "git_commit": manifests["qwen4"].get("git", {}).get("commit"),
            "dirty": manifests["qwen4"].get("git", {}).get("dirty"),
            "tracked_dirty": manifests["qwen4"].get("git", {}).get("tracked_dirty"),
            "model_digest": manifests["qwen4"]["models"]["detector"]["llm"].get("digest"),
            "think": manifests["qwen4"]["models"]["detector"]["llm"].get("think"),
            "num_ctx": manifests["qwen4"]["models"]["detector"]["llm"].get("num_ctx"),
            "draft_num_predict": manifests["qwen4"]["models"]["detector"]["llm"].get("draft_num_predict"),
            "blob_sha256": (
                (run_dirs["qwen4"] / "env" / "model_blob_sha256.txt").read_text(encoding="utf-8")
                .split("Hash", 1)[1].split(":", 1)[1].strip().splitlines()[0]
                if "Hash" in (run_dirs["qwen4"] / "env" / "model_blob_sha256.txt").read_text(encoding="utf-8")
                else None
            ),
        },
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "qwen4_comparison.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
