import json
from pathlib import Path

from voicedeid.run_experiment import run_experiment
from voicedeid.verify import _expected_dialogue_counts, verify_run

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
