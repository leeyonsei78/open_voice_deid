import json
import wave

import numpy as np

from voicedeid.zeroth_adapter import build_zeroth_splits, parse_zeroth_directory


def _wav(path):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes((np.zeros(1600, dtype=np.int16)).tobytes())


def test_parse_and_split_zeroth_fixture(tmp_path):
    root = tmp_path / "zeroth"
    root.mkdir()
    rows = []
    for speaker in range(4):
        for utt in range(4):
            name = f"speaker_{speaker}_{utt}.wav"
            _wav(root / name)
            rows.append({"wav": name, "speaker_id": f"{speaker}", "text": f"가상 문장 {speaker} {utt}"})
    (root / "metadata.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8"
    )
    parsed = parse_zeroth_directory(root)
    assert len(parsed) == 16
    train, test, meta = build_zeroth_splits(
        root, n_speakers=4, n_enroll_utts=2, n_test_utts=2, seed=7
    )
    assert len(train) == 4 and len(test) == 4
    assert {d.speakers[0].speaker_id for d in train}.isdisjoint(
        {d.speakers[0].speaker_id for d in test}
    )
    assert all(not d.fictional and not d.gold and d.audio_path for d in train + test)
    assert meta["license"] == "CC BY 4.0" and meta["n_speakers"] == 4
