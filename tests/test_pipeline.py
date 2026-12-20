import csv
import json
from pathlib import Path

import yaml

from voicedeid.run_experiment import run_experiment


def _tiny_cfg(tmp_path):
    cfg = {
        "run_name": "t",
        "project": "voice-deid-pilot",
        "seed": 7,
        "runs_dir": str(tmp_path),
        "data": {"n_train": 3, "n_test": 3},
        "audio": {"sample_rate": 16000, "turn_gap_s": 0.35},
        "tts": {"backend": "mock"},
        "asr": {
            "pipeline": {"backend": "mock", "name": "pipeline", "char_sub_rate": 0.03, "char_del_rate": 0.005,
                         "char_ins_rate": 0.003, "time_jitter_s": 0.045, "seed_salt": "p"},
            "eval": {"backend": "mock", "name": "eval", "char_sub_rate": 0.02, "char_del_rate": 0.005,
                     "char_ins_rate": 0.003, "time_jitter_s": 0.03, "seed_salt": "e"},
        },
        "detection": {"base_margin_s": 0.06, "low_conf_threshold": 0.6, "low_conf_extra_margin_s": 0.04},
        "redaction": {"method": "silence", "length_normalization": {"enabled": True, "duration_s": 0.8}},
        "vc": {"backend": "mock", "n_peaks": 3, "segment_by_turn": True},
        "conditions": ["A", "B", "C", "D1", "D2", "S"],
        "embedding": {"backend": "spectral"},
        "scoring": {"bootstrap_n": 100, "eer_bootstrap_n": 30, "s1_attack_modes": ["lazy_informed"]},
        "max_retries": 0,
    }
    p = tmp_path / "tiny.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return p


def test_tiny_end_to_end_run(tmp_path):
    cfg_path = _tiny_cfg(tmp_path)
    out = run_experiment(cfg_path, run_id="r1", verbose=False)
    out = Path(out)
    for name in ("raw.jsonl", "metrics.csv", "report.md", "comparisons.csv", "manifest.json", "config_resolved.json", "llm_calls.jsonl"):
        assert (out / name).exists(), name

    recs = [json.loads(l) for l in (out / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == (3 + 3) * 6
    assert all(r["error"] is None for r in recs)

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["failures"] == []
    assert manifest["models"]["tts"]["id"].startswith("mock")
    assert len(manifest["protocol_hash"]) == 64 and manifest["code_hash"]
    assert manifest["llm_stats"]["calls"] == 0
    assert len(manifest["llm_stats"]["by_record"]) == len(recs)
    assert all(record["llm_stats"]["calls"] == 0 for record in recs)

    with open(out / "metrics.csv", encoding="utf-8-sig") as f:
        rows = {r["condition"]: r for r in csv.DictReader(f)}
    assert set(rows) == {"A", "B", "C", "D1", "D2", "S"}
    l1 = {k: float(v["l1"]) for k, v in rows.items()}
    assert l1["S"] == 0.0
    assert l1["A"] > 0.5 and l1["C"] < l1["A"] and l1["D1"] < l1["B"]
    assert float(rows["A"]["o1"]) == 0.0 and float(rows["C"]["o1"]) > 0.0
    assert float(rows["A"]["r1"]) == 0.0 and float(rows["C"]["r1"]) > 0.5
    # 상담유형 분류기(U2) 결과가 채워진다
    assert rows["A"]["u2_acc"] != "" and 0 <= float(rows["A"]["u2_acc"]) <= 1

    report = (out / "report.md").read_text(encoding="utf-8")
    assert " 개인정보 " in report and "고유식별정보" in report and "개인신용정보" in report and "병력정보" in report
    assert "민감" not in report
    assert "100% 허구" in report

    # manifest protocol_hash 가 설정과 연결된다
    resolved = json.loads((out / "config_resolved.json").read_text(encoding="utf-8"))
    from voicedeid.manifest import protocol_hash
    assert manifest["protocol_hash"] == protocol_hash(resolved)
