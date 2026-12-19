from voicedeid.analysis import aggregate_e1, make_analysis_report


def test_aggregate_e1_counts_and_rates():
    records = [
        {
            "split": "test", "condition": "D1", "error": None,
            "leaks": [
                {"category": "personal_info", "cause": "asr_error"},
                {"category": "personal_info", "cause": "detection_miss"},
                {"category": "medical", "cause": "other"},
            ],
        }
    ]
    out = aggregate_e1(records)
    assert out["D1"]["personal_info"]["asr_error"] == 1
    assert out["D1"]["personal_info"]["detection_miss_rate"] == 0.5
    assert out["D1"]["medical"]["total"] == 1


def test_analysis_report_handles_missing_conditions_and_zero_gold(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(
        '{"run_id":"r","config":{"conditions":["A","D1"],"data":{"n_train":0,"n_test":0}}}',
        encoding="utf-8",
    )
    (run / "metrics.csv").write_text(
        "condition,n_dialogues,n_gold,l1,l1_full,l1_partial,r1,o1,u1,u2_acc,"
        "s1_ignorant_eer,s1_lazy_informed_eer,s1_semi_informed_eer\n"
        "A,0,0,,,,,,,,,\nD1,0,0,,,,,,,,,\n",
        encoding="utf-8-sig",
    )
    (run / "raw.jsonl").write_text("", encoding="utf-8")
    report = make_analysis_report(run)
    assert "D1/D2 순서 효과" in report
    assert "해당 없음(gold 없음" in report
