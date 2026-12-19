from pathlib import Path

from scripts.recompute_metrics import main as recompute_main
from voicedeid.run_experiment import run_experiment

from test_pipeline import _tiny_cfg


def test_recompute_matches_new_run_and_rejects_mutation(tmp_path):
    run_dir = Path(run_experiment(_tiny_cfg(tmp_path), run_id="recompute", verbose=False))
    assert recompute_main(["--run-dir", str(run_dir)]) == 0
    metrics = run_dir / "metrics.csv"
    text = metrics.read_text(encoding="utf-8-sig")
    metrics.write_text(text.replace("0.0000", "0.1234", 1), encoding="utf-8-sig")
    assert recompute_main(["--run-dir", str(run_dir)]) == 1
