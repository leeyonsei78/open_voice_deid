import json
from pathlib import Path

from voicedeid.run_experiment import run_experiment
from voicedeid.verify import main, verify_run

from test_pipeline import _tiny_cfg


def test_verify_new_run_and_detects_artifact_tampering(tmp_path):
    run_dir = Path(run_experiment(_tiny_cfg(tmp_path), run_id="verify_ok", verbose=False))
    result = verify_run(run_dir)
    assert result["ok"], result
    assert (run_dir / "embeddings.jsonl").exists()

    raw = run_dir / "raw.jsonl"
    raw.write_text(raw.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    bad = verify_run(run_dir)
    assert not bad["ok"]
    assert any("sha256" in e for e in bad["errors"])


def test_verify_detects_schema_and_protocol_mutations(tmp_path):
    run_dir = Path(run_experiment(_tiny_cfg(tmp_path), run_id="verify_mutate", verbose=False))
    metrics = run_dir / "metrics.csv"
    text = metrics.read_text(encoding="utf-8-sig")
    metrics.write_text(text.replace("condition,", "wrong,", 1), encoding="utf-8-sig")
    result = verify_run(run_dir)
    assert not result["ok"]
    assert any("metrics.csv 헤더" in e for e in result["errors"])

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["protocol_hash"] = "0" * 64
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    result = verify_run(run_dir)
    assert not result["ok"]
    assert any("protocol_hash" in e for e in result["errors"])


def test_verify_cli_returns_status(tmp_path):
    run_dir = Path(run_experiment(_tiny_cfg(tmp_path), run_id="verify_cli", verbose=False))
    assert main(["--run-dir", str(run_dir), "--json"]) == 0
