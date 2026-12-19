import json
from pathlib import Path

import pytest
import yaml

import voicedeid.run_experiment as runner
from test_pipeline import _tiny_cfg


def _small_cfg(tmp_path, conditions=("A", "B")):
    path = _tiny_cfg(tmp_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["data"]["n_train"] = 1
    cfg["data"]["n_test"] = 1
    cfg["conditions"] = list(conditions)
    cfg["max_retries"] = 1
    cfg["scoring"]["s1_attack_modes"] = ["lazy_informed"]
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def _raw_records(path: Path):
    return [
        json.loads(line)
        for line in (path / "raw.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _embedding_keys(path: Path):
    rows = [
        json.loads(line)
        for line in (path / "embeddings.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [
        (row["split"], row["condition"], row["dialogue_id"], row["turn_id"], row["speaker_id"])
        for row in rows
    ]


def test_retry_commits_one_condition_only_after_embedding_succeeds(tmp_path, monkeypatch):
    config = _small_cfg(tmp_path, ("A",))
    original = runner.extract_utterance_embeddings
    calls = 0

    def fail_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient embedding failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "extract_utterance_embeddings", fail_once)
    out = Path(runner.run_experiment(config, run_id="retry", verbose=False))
    records = _raw_records(out)
    keys = [(r["split"], r["dialogue_id"], r["condition"]) for r in records]

    assert len(records) == 2  # train/test, not an extra record for the failed attempt
    assert len(keys) == len(set(keys))
    assert all(record["error"] is None for record in records)
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["failures"]
    embedding_keys = _embedding_keys(out)
    assert len(embedding_keys) == len(set(embedding_keys))


def test_resume_skips_persisted_conditions_without_duplicates(tmp_path, monkeypatch):
    config = _small_cfg(tmp_path, ("A", "B"))
    original = runner.run_condition
    calls = 0

    def interrupt_after_first(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "run_condition", interrupt_after_first)
    with pytest.raises(KeyboardInterrupt):
        runner.run_experiment(config, run_id="resume", verbose=False)

    partial = tmp_path / "resume"
    partial_records = _raw_records(partial)
    assert len(partial_records) == 1
    assert (partial / "config_resolved.json").exists()

    monkeypatch.setattr(runner, "run_condition", original)
    out = Path(runner.run_experiment(config, run_id="resume", verbose=False, resume=True))
    records = _raw_records(out)
    keys = [(r["split"], r["dialogue_id"], r["condition"]) for r in records]

    assert len(records) == 4  # 1 train + 1 test, each with A and B
    assert len(keys) == len(set(keys))
    embedding_keys = _embedding_keys(out)
    assert len(embedding_keys) == len(set(embedding_keys))
