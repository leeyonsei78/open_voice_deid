import json
from pathlib import Path

from voicedeid.run_experiment import run_experiment
from voicedeid.verify import _expected_dialogue_counts, _validate_raw, verify_run

from test_pipeline import _tiny_cfg


def test_limit_counts_are_recorded_and_used_by_verify(tmp_path):
    out = Path(run_experiment(_tiny_cfg(tmp_path), run_id="limit1", limit_dialogues=1, verbose=False))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["actual_data"] == {"n_train": 1, "n_test": 1, "limit": 1}
    assert verify_run(out)["ok"]


def test_verify_legacy_manifest_falls_back_to_config_counts():
    manifest = {
        "config": {"data": {"n_train": 3, "n_test": 2}, "conditions": ["A", "B"]},
    }
    assert _expected_dialogue_counts(manifest) == (3, 2)


def test_verify_zeroth_uses_raw_counts_when_legacy_actual_data_is_wrong(tmp_path):
    raw = tmp_path / "raw.jsonl"
    rows = []
    for split in ("train", "test"):
        for index in range(20):
            for condition in ("A", "B", "D1"):
                rows.append({
                    "dialogue_id": f"{split}_{index:02d}",
                    "condition": condition,
                    "split": split,
                    "n_gold": 0,
                    "leaks": [],
                    "e1_causes": {},
                    "error": None,
                    "retries": 0,
                })
    raw.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    manifest = {
        "config": {
            "data": {
                "source": "zeroth_korean",
                "n_train": 0,
                "n_test": 12,
            },
            "conditions": ["A", "B", "D1"],
        },
        "actual_data": {"n_train": 0, "n_test": 12, "limit": None},
    }
    errors = []
    warnings = []
    records, _ = _validate_raw(tmp_path, manifest, errors, warnings)
    assert len(records) == 120
    assert errors == []
    assert any("raw=(20, 20)" in warning for warning in warnings)
