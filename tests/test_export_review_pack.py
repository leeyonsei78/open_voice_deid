import csv
import importlib
import json
from pathlib import Path

import numpy as np

from scripts.export_review_pack import export_review_pack
from voicedeid.schema import AsrResult
from voicedeid.scripts_gen import generate_split
from voicedeid.tts import MockTtsBackend, synthesize_dialogue, write_wav

exporter = importlib.import_module("scripts.export_review_pack")


def _config(llm_enabled: bool) -> dict:
    return {
        "seed": 17,
        "data": {"n_train": 0, "n_test": 1},
        "audio": {"sample_rate": 16000, "turn_gap_s": 0.35},
        "tts": {"backend": "mock"},
        "asr": {
            "pipeline": {"backend": "mock"},
            "eval": {"backend": "mock"},
        },
        "detection": {"llm": {"enabled": llm_enabled}},
        "redaction": {
            "method": "silence",
            "length_normalization": {"enabled": True, "duration_s": 0.8},
        },
        "vc": {"backend": "mock", "segment_by_turn": True},
        "conditions": ["A", "C", "D1"],
    }


def _record(dialogue, condition: str, text: str, leak_type: str, interval: dict) -> dict:
    return {
        "dialogue_id": dialogue.dialogue_id,
        "condition": condition,
        "split": "test",
        "error": None,
        "eval_asr_text": text,
        "duration": dialogue.duration,
        "gold_spans": [
            {
                "item_id": gold.item_id,
                "category": gold.category.value,
                "subtype": gold.subtype,
                "char_start": gold.char_start,
                "char_end": gold.char_end,
                "time_start": gold.time_start,
                "time_end": gold.time_end,
            }
            for gold in dialogue.gold
        ],
        "intervals": [interval],
        "leaks": [
            {
                "item_id": gold.item_id,
                "category": gold.category.value,
                "subtype": gold.subtype,
                "is_number": gold.is_number,
                "leak_type": leak_type,
                "restored_digits": "123" if gold.is_number and leak_type != "none" else "",
                "matched_len": 3 if leak_type != "none" else 0,
            }
            for gold in dialogue.gold
        ],
    }


def _make_run(tmp_path: Path, name: str, llm_enabled: bool, rows: list[dict]) -> Path:
    run = tmp_path / name
    run.mkdir()
    config = _config(llm_enabled)
    (run / "manifest.json").write_text(
        json.dumps({"seed": 17, "config": config}, ensure_ascii=False),
        encoding="utf-8",
    )
    (run / "raw.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return run


def test_export_review_pack_reads_raw_records_and_marks_script(tmp_path):
    dialogue = generate_split("test", 1, 17)[0]
    synthesized = synthesize_dialogue(dialogue, MockTtsBackend())
    interval = {
        "start": dialogue.gold[0].time_start,
        "end": dialogue.gold[0].time_end,
        "method": "silence",
        "kind": "detection",
        "normalized": False,
        "is_number": dialogue.gold[0].is_number,
        "source_text": dialogue.gold[0].surface,
        "category": dialogue.gold[0].category.value,
    }
    rule_rows = [
        _record(dialogue, "A", "original transcript", "full", interval),
        _record(dialogue, "C", "rule transcript", "none", interval),
    ]
    llm_rows = [
        _record(dialogue, "C", "llm C transcript", "partial", interval),
        _record(dialogue, "D1", "llm D1 transcript", "none", interval),
    ]
    rule = _make_run(tmp_path, "rule", False, rule_rows)
    llm = _make_run(tmp_path, "llm", True, llm_rows)

    out, summary = export_review_pack(
        [rule, llm],
        split="test",
        dialogues="3",
        out=tmp_path / "review_pack",
        verify_eval=False,
    )

    dialogue_dir = out / dialogue.dialogue_id
    assert (out / "README.md").exists()
    assert (dialogue_dir / "A.wav").exists()
    assert (dialogue_dir / "C_rule.wav").exists()
    assert (dialogue_dir / "C_llm.wav").exists()
    assert (dialogue_dir / "D1_llm.wav").exists()
    assert "personal_info/" in (dialogue_dir / "script.txt").read_text(encoding="utf-8")
    assert (dialogue_dir / "stt_C_llm.txt").read_text(encoding="utf-8") == "llm C transcript"

    with (dialogue_dir / "items.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(dialogue.gold)
    assert rows[0]["llm_C_leak_type"] == "partial"
    assert rows[0]["llm_C_remaining_chars"] == "3"
    assert summary[dialogue.dialogue_id]["llm_C"]["partial"] == len(dialogue.gold)
    assert synthesized.duration == dialogue.duration


def test_verify_first_allows_wav_text_drift_when_leaks_match(tmp_path, monkeypatch):
    dialogue = generate_split("test", 1, 17)[0]
    synthesize_dialogue(dialogue, MockTtsBackend())
    record = _record(
        dialogue,
        "C",
        "raw transcript",
        "none",
        {
            "start": dialogue.gold[0].time_start,
            "end": dialogue.gold[0].time_end,
            "method": "silence",
        },
    )
    config = _config(False)
    config["asr"]["eval"] = {
        "backend": "faster_whisper",
        "model": "large-v3-turbo",
        "compute_type": "int8",
    }
    pack_dir = tmp_path / "pack" / dialogue.dialogue_id
    pack_dir.mkdir(parents=True)
    write_wav(pack_dir / "C_llm.wav", np.zeros(16000, dtype=np.float32), 16000)

    class FakeEvalAsr:
        calls = 0

        def transcribe(self, audio, sr):
            self.calls += 1
            text = "raw transcript" if self.calls == 1 else "file transcript drift"
            return AsrResult(text=text, words=[])

    fake = FakeEvalAsr()
    monkeypatch.setattr(exporter, "build_asr_backend", lambda *args, **kwargs: fake)

    result = exporter._verify_first(
        pack_dir,
        record,
        config,
        dialogue,
        np.zeros(16000, dtype=np.float32),
        16000,
    )

    assert result == "확인 1 일치; 확인 2 전사 불일치(누출 판정 일치)"
    assert fake.calls == 2
    verification = (pack_dir.parent / "verification.md").read_text(encoding="utf-8")
    assert "전사 불일치(계속 진행)" in verification
    assert '"status": "all matched"' in verification
