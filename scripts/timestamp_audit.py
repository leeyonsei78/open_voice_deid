"""raw.jsonl에 기록된 골드·탐지 시간 스팬의 오차를 요약한다."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def audit(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    reconstructed: dict[str, list[dict]] = {}
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        cfg = manifest.get("config") or {}
        from voicedeid.scripts_gen import generate_split
        from voicedeid.tts import build_tts_backend, synthesize_dialogue

        tts_cfg = cfg.get("tts", {})
        if tts_cfg.get("backend") and tts_cfg.get("backend") != "mock":
            backend = build_tts_backend(tts_cfg, ROOT)
            for split in ("train", "test"):
                for dialogue in generate_split(split, int((cfg.get("data") or {}).get(f"n_{split}", 0)), int(cfg.get("seed", 0))):
                    if dialogue.dialogue_id not in reconstructed:
                        synthesize_dialogue(
                            dialogue, backend,
                            sr=int((cfg.get("audio") or {}).get("sample_rate", 16000)),
                            turn_gap_s=float((cfg.get("audio") or {}).get("turn_gap_s", 0.35)),
                        )
                        reconstructed[dialogue.dialogue_id] = [
                            {
                                "item_id": g.item_id,
                                "category": g.category.value,
                                "subtype": g.subtype,
                                "char_start": g.char_start,
                                "char_end": g.char_end,
                                "time_start": g.time_start,
                                "time_end": g.time_end,
                            }
                            for g in dialogue.gold
                        ]
    except Exception:
        # run에 gold_spans가 있으면 재구성 실패는 관측값을 막지 않는다.
        reconstructed = {}
    starts: list[float] = []
    ends: list[float] = []
    matched = 0
    total_gold = 0
    for line in (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        raw_golds = rec.get("gold_spans") or reconstructed.get(rec.get("dialogue_id"), [])
        golds = [g for g in raw_golds if g.get("time_start") is not None and g.get("time_end") is not None]
        detections = rec.get("detection_spans", [])
        total_gold += len(golds)
        used: set[int] = set()
        for gold in golds:
            candidates = [
                (i, d) for i, d in enumerate(detections)
                if i not in used
                and int(d.get("char_end", 0)) > int(gold.get("char_start", 0))
                and int(d.get("char_start", 0)) < int(gold.get("char_end", 0))
            ]
            if not candidates:
                # ASR 오류로 문자 위치가 달라져도 규칙 탐지의 category/subtype과
                # 가장 가까운 시간 스팬을 이용해 시간 정렬 오차를 별도로 남긴다.
                candidates = [
                    (i, d) for i, d in enumerate(detections)
                    if i not in used
                    and d.get("category") == gold.get("category")
                    and d.get("subtype") == gold.get("subtype")
                ]
            if not candidates:
                continue
            i, detection = min(
                candidates,
                key=lambda item: abs(float(item[1].get("raw_time_start", 0.0)) - float(gold["time_start"])),
            )
            used.add(i)
            matched += 1
            starts.append(abs(float(detection.get("raw_time_start", 0.0)) - float(gold["time_start"])))
            ends.append(abs(float(detection.get("raw_time_end", 0.0)) - float(gold["time_end"])))

    def stats(values: list[float]) -> dict:
        if not values:
            return {"n": 0, "mean": None, "median": None, "p95": None, "over_0_5s": None}
        arr = np.asarray(values, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "over_0_5s": float(np.mean(arr > 0.5)),
        }

    return {
        "gold_items": total_gold,
        "matched_items": matched,
        "unmatched_items": total_gold - matched,
        "start_error_s": stats(starts),
        "end_error_s": stats(ends),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)
    print(json.dumps(audit(args.run_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
