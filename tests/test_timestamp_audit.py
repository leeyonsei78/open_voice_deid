import json

import pytest

from scripts.timestamp_audit import audit


def test_timestamp_audit_summary(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "raw.jsonl").write_text(json.dumps({
        "gold_spans": [{"item_id": "g", "char_start": 2, "char_end": 5, "time_start": 1.0, "time_end": 1.5}],
        "detection_spans": [{
            "char_start": 2, "char_end": 5, "raw_time_start": 1.2, "raw_time_end": 1.4,
        }],
    }) + "\n", encoding="utf-8")
    result = audit(run)
    assert result["matched_items"] == 1
    assert result["start_error_s"]["mean"] == pytest.approx(0.2)
    assert result["end_error_s"]["mean"] == pytest.approx(0.1)
