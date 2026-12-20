"""로컬 Zeroth-Korean(CC BY 4.0) 파일을 Dialogue로 바꾸는 어댑터.

네트워크 다운로드는 하지 않는다. 사용자가 내려받아 둔 ``data/zeroth``만
읽으며, 음성 원음은 git에 넣지 않는다. 배포본마다 매니페스트 형식이 달라질
수 있어 JSONL/TSV/TXT sidecar와 파일명·상위 폴더 화자 추론을 함께 지원한다.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schema import Dialogue, SpeakerProfile, Turn


@dataclass(frozen=True)
class ZerothUtterance:
    path: Path
    speaker_id: str
    text: str


def _speaker_from_name(path: Path) -> str:
    for part in (path.parent.name, path.stem):
        match = re.search(r"(?:speaker|spk|talker)[_-]?([A-Za-z0-9]+)", part, re.I)
        if match:
            return f"zeroth_{match.group(1)}"
    return f"zeroth_{path.parent.name or 'unknown'}"


def _audio_index(root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for pattern in ("*.wav", "*.flac"):
        for path in sorted(root.rglob(pattern)):
            out[path.name] = path
            out[path.stem] = path
            out[path.as_posix()] = path
            try:
                out[path.relative_to(root).as_posix()] = path
            except ValueError:
                pass
    return out


def _read_sidecar(path: Path, audios: dict[str, Path]) -> list[ZerothUtterance]:
    entries: list[ZerothUtterance] = []
    # OpenSLR 40 uses one line per utterance in ``*.trans.txt``:
    # ``<audio-stem> <Korean transcript>`` (whitespace, not a TSV file).
    is_zeroth_trans = path.name.lower().endswith(".trans.txt")
    if is_zeroth_trans:
        rows = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            fields = line.strip().split(maxsplit=1)
            if len(fields) == 2:
                rows.append((fields[0], fields[1]))
    elif path.suffix.lower() == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    else:
        rows = []
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.reader(f, delimiter="\t"):
                if row:
                    rows.append(row)
    for row in rows:
        if is_zeroth_trans:
            ref, text = row
            speaker = None
        elif isinstance(row, dict):
            ref = row.get("wav") or row.get("audio") or row.get("path") or row.get("file")
            text = row.get("text") or row.get("transcript") or row.get("sentence") or ""
            speaker = row.get("speaker_id") or row.get("speaker") or row.get("spk_id")
        else:
            ref = row[0] if row else ""
            text = row[-1] if len(row) >= 2 else ""
            speaker = row[1] if len(row) >= 3 else None
        if not ref or not str(text).strip():
            continue
        ref_s = str(ref).replace("\\", "/")
        audio = audios.get(ref_s) or audios.get(Path(ref_s).name) or audios.get(Path(ref_s).stem)
        if audio is None:
            continue
        speaker_id = f"zeroth_{speaker}" if speaker else _speaker_from_name(audio)
        entries.append(ZerothUtterance(audio, speaker_id, str(text).strip()))
    return entries


def parse_zeroth_directory(root: str | Path) -> list[ZerothUtterance]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Zeroth 디렉터리가 없습니다: {root}")
    audios = _audio_index(root)
    sidecars = [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in {".jsonl", ".tsv", ".txt"}
        and p.name.lower() not in {"source.json", "readme.txt"}
    ]
    entries: list[ZerothUtterance] = []
    for sidecar in sidecars:
        entries.extend(_read_sidecar(sidecar, audios))
    # sidecar가 없는 배포본은 audio 옆 transcript.txt 또는 파일명 stem.txt를 시도한다.
    if not entries:
        for audio in sorted(set(audios.values())):
            txt = audio.with_suffix(".txt")
            if txt.is_file():
                text = txt.read_text(encoding="utf-8").strip()
                if text:
                    entries.append(ZerothUtterance(audio, _speaker_from_name(audio), text))
    unique: dict[str, ZerothUtterance] = {}
    for item in entries:
        unique[str(item.path.resolve())] = item
    if not unique:
        raise ValueError(f"Zeroth wav·전사 sidecar를 찾지 못했습니다: {root}")
    return sorted(unique.values(), key=lambda x: (x.speaker_id, x.path.name))


def _audio_duration(path: Path) -> float:
    # Reuse the same WAV/FLAC reader as the experiment so adapter statistics
    # and the actual run use identical duration semantics.
    from .tts import read_wav

    audio, sr = read_wav(path)
    return len(audio) / max(1, sr)


def build_zeroth_splits(
    root: str | Path,
    *,
    n_speakers: int = 20,
    n_enroll_utts: int = 2,
    n_test_utts: int = 2,
    seed: int = 0,
) -> tuple[list[Dialogue], list[Dialogue], dict[str, Any]]:
    entries = parse_zeroth_directory(root)
    by_speaker: dict[str, list[ZerothUtterance]] = {}
    for item in entries:
        by_speaker.setdefault(item.speaker_id, []).append(item)
    eligible = [s for s in sorted(by_speaker) if len(by_speaker[s]) >= n_enroll_utts + n_test_utts]
    if len(eligible) < n_speakers:
        raise ValueError(
            f"화자당 등록·시험 발화를 만족하는 화자가 부족합니다: "
            f"{len(eligible)} < {n_speakers}"
        )
    selected = eligible[:n_speakers]
    # train/test 화자를 분리한다. 각 split 내부에는 같은 화자의 서로 다른 발화가
    # 있어 S1 시험쌍을 만들 수 있다.
    n_train_speakers = max(1, len(selected) // 2)
    train_speakers = selected[:n_train_speakers]
    test_speakers = selected[n_train_speakers:]

    def make(split: str, speakers: list[str], count: int) -> list[Dialogue]:
        out: list[Dialogue] = []
        serial = 0
        for speaker in speakers:
            for item in by_speaker[speaker][:count]:
                duration = _audio_duration(item.path)
                did = f"zeroth_{split}_{serial:04d}"
                profile = SpeakerProfile(
                    speaker_id=item.speaker_id,
                    role="customer",
                    gender="U",
                    age_group="unknown",
                    voice="zeroth-korean",
                )
                turn = Turn(
                    turn_id=f"{did}_t00", index=0, speaker_id=item.speaker_id,
                    role="customer", text=item.text, start=0.0, end=duration,
                )
                out.append(Dialogue(
                    dialogue_id=did, template_id="zeroth_korean",
                    consultation_type="zeroth_korean", split=split, seed=seed + serial,
                    speakers=[profile], turns=[turn], gold=[], duration=duration,
                    fictional=False, audio_path=str(item.path.resolve()),
                    source_metadata={"dataset": "Zeroth-Korean", "license": "CC BY 4.0"},
                ))
                serial += 1
        return out

    train = make("train", train_speakers, n_enroll_utts)
    test = make("test", test_speakers, n_test_utts)
    metadata = {
        "source": "zeroth_korean",
        "license": "CC BY 4.0",
        "root_name": Path(root).name,
        "n_speakers": len(selected),
        "n_train_speakers": len(train_speakers),
        "n_test_speakers": len(test_speakers),
        "n_utterances": len(train) + len(test),
        "n_train_utterances": len(train),
        "n_test_utterances": len(test),
        "n_gold": 0,
    }
    return train, test, metadata
