"""기존 실행 증거에서 논문 검수용 대화 묶음을 만든다.

이 스크립트는 ``runs``를 입력으로만 사용한다. 탐지기, 파이프라인 ASR,
LLM은 재실행하지 않고, 저장된 ``raw.jsonl``의 제거 구간과 기존 TTS 캐시를
사용해 WAV를 재생성한다. 마지막으로 요청된 무결성 확인을 위해 선택된 첫
대화의 C_llm WAV만 eval ASR로 한 번 확인한다.

예::

    python scripts/export_review_pack.py ^
      --run-dir runs/main_cpu_rule_v1 ^
      --run-dir runs/main_cpu_llm_v1 ^
      --split test --dialogues 3 --out runs/review_pack
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voicedeid.asr import build_asr_backend  # noqa: E402
from voicedeid.conditions import _interval_seed  # noqa: E402
from voicedeid.metrics import judge_leak  # noqa: E402
from voicedeid.redact import redact_audio  # noqa: E402
from voicedeid.schema import RedactionInterval  # noqa: E402
from voicedeid.scripts_gen import generate_split  # noqa: E402
from voicedeid.tts import build_tts_backend, read_wav, synthesize_dialogue, write_wav  # noqa: E402
from voicedeid.vc import build_anonymizer  # noqa: E402


REQUIRED_CONDITIONS = {
    "rule": ("A", "C"),
    "llm": ("C", "D1"),
}
class ReviewPackError(RuntimeError):
    """입력 증거가 검수 묶음을 만들 수 없을 때 발생한다."""


class ReproductionMismatch(ReviewPackError):
    """재생성한 C_llm WAV의 eval ASR이 원시 기록과 다를 때 발생한다."""


@dataclass(frozen=True)
class RunData:
    path: Path
    manifest: dict[str, Any]
    records: dict[tuple[str, str], dict[str, Any]]
    llm_enabled: bool

    @property
    def config(self) -> dict[str, Any]:
        config = self.manifest.get("config")
        if not isinstance(config, dict):
            raise ReviewPackError(f"{self.path}: manifest.config가 없습니다.")
        return config

    @property
    def seed(self) -> int:
        try:
            return int(self.manifest["seed"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ReviewPackError(f"{self.path}: manifest.seed가 없습니다.") from exc


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReviewPackError(f"{path}를 읽을 수 없습니다: {exc}") from exc
    if not isinstance(value, dict):
        raise ReviewPackError(f"{path}: JSON 객체가 아닙니다.")
    return value


def _load_run(path_value: str | Path) -> RunData:
    path = Path(path_value)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    if not path.is_dir():
        raise ReviewPackError(f"run 디렉터리가 없습니다: {path}")
    manifest = _read_json(path / "manifest.json")
    raw_path = path / "raw.jsonl"
    if not raw_path.is_file():
        raise ReviewPackError(f"{path}: raw.jsonl이 없습니다.")

    config = manifest.get("config") or {}
    llm_config = config.get("detection", {}).get("llm", {}) if isinstance(config, dict) else {}
    llm_enabled = bool(llm_config.get("enabled", False)) if isinstance(llm_config, dict) else False

    records: dict[tuple[str, str], dict[str, Any]] = {}
    for line_no, line in enumerate(raw_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReviewPackError(f"{raw_path}:{line_no}: JSON 파싱 실패: {exc}") from exc
        if not isinstance(record, dict):
            raise ReviewPackError(f"{raw_path}:{line_no}: 레코드가 객체가 아닙니다.")
        key = (str(record.get("split", "")), str(record.get("dialogue_id", "")))
        condition = str(record.get("condition", ""))
        if not key[0] or not key[1] or not condition:
            raise ReviewPackError(f"{raw_path}:{line_no}: split/dialogue_id/condition이 없습니다.")
        full_key = (key[0], f"{key[1]}|{condition}")
        if full_key in records:
            raise ReviewPackError(f"{raw_path}: 중복 raw 레코드 {full_key}")
        records[full_key] = record
    return RunData(path=path, manifest=manifest, records=records, llm_enabled=llm_enabled)


def _record(run: RunData, split: str, dialogue_id: str, condition: str) -> dict[str, Any]:
    key = (split, f"{dialogue_id}|{condition}")
    try:
        record = run.records[key]
    except KeyError as exc:
        raise ReviewPackError(
            f"{run.path}: {split}/{dialogue_id}/{condition} raw 레코드가 없습니다."
        ) from exc
    if record.get("error"):
        raise ReviewPackError(
            f"{run.path}: {split}/{dialogue_id}/{condition} 실행 실패: {record['error']}"
        )
    return record


def _classify_runs(run_dirs: list[str | Path]) -> tuple[RunData, RunData]:
    runs = [_load_run(path) for path in run_dirs]
    rule = [run for run in runs if not run.llm_enabled]
    llm = [run for run in runs if run.llm_enabled]
    if len(rule) != 1 or len(llm) != 1:
        labels = ", ".join(
            f"{run.path.name}={'llm' if run.llm_enabled else 'rule'}" for run in runs
        )
        raise ReviewPackError(
            "입력 run은 detection.llm.enabled=false인 규칙 run 1개와 "
            f"true인 LLM run 1개여야 합니다. 현재: {labels}"
        )
    return rule[0], llm[0]


def _setting(config: dict[str, Any], key: str) -> Any:
    value = config
    for part in key.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _check_replay_compatibility(rule: RunData, llm: RunData) -> None:
    if rule.seed != llm.seed:
        raise ReviewPackError(f"두 run의 manifest.seed가 다릅니다: {rule.seed} != {llm.seed}")
    for key in ("audio", "tts", "redaction", "vc", "data.source"):
        left = _setting(rule.config, key)
        right = _setting(llm.config, key)
        if left != right:
            raise ReviewPackError(f"재생성 설정이 다릅니다: {key}: {left!r} != {right!r}")
    for run in (rule, llm):
        source = _setting(run.config, "data.source")
        if source:
            raise ReviewPackError(
                f"{run.path}: data.source={source!r}은 TTS 캐시 기반 재생성 대상이 아닙니다."
            )
        sample_rate = int(_setting(run.config, "audio.sample_rate") or 16000)
        if sample_rate != 16000:
            raise ReviewPackError(f"{run.path}: sample_rate={sample_rate}은 지원하지 않습니다.")


def _dialogue_index(dialogue_id: str) -> int:
    match = re.search(r"_(\d+)$", dialogue_id)
    if not match:
        raise ReviewPackError(f"대화 ID에서 split index를 읽을 수 없습니다: {dialogue_id}")
    return int(match.group(1))


def _selected_dialogue_ids(
    run: RunData,
    split: str,
    dialogues: str,
) -> list[str]:
    ids = {
        record["dialogue_id"]
        for (record_split, _), record in run.records.items()
        if record_split == split and record.get("condition") == "A"
    }
    if not ids:
        raise ReviewPackError(f"{run.path}: split={split}의 A 레코드가 없습니다.")
    ordered = sorted(ids, key=lambda value: (_dialogue_index(value), value))
    if dialogues == "all":
        return ordered
    try:
        count = int(dialogues)
    except ValueError as exc:
        raise ReviewPackError("--dialogues는 양의 정수 또는 all이어야 합니다.") from exc
    if count <= 0:
        raise ReviewPackError("--dialogues는 양의 정수 또는 all이어야 합니다.")
    return ordered[:count]


def _generate_dialogues(
    split: str,
    dialogue_ids: list[str],
    seed: int,
) -> dict[str, Any]:
    max_index = max(_dialogue_index(dialogue_id) for dialogue_id in dialogue_ids)
    generated = generate_split(split, max_index + 1, seed)
    by_id = {dialogue.dialogue_id: dialogue for dialogue in generated}
    missing = [dialogue_id for dialogue_id in dialogue_ids if dialogue_id not in by_id]
    if missing:
        raise ReviewPackError(f"대본을 결정적으로 재생성할 수 없는 dialogue_id: {missing}")
    return {dialogue_id: by_id[dialogue_id] for dialogue_id in dialogue_ids}


def _edge_cache_missing(backend: Any, dialogues: list[Any]) -> list[str]:
    if getattr(backend, "name", None) != "edge_tts":
        return []
    cache_dir = Path(backend.cache_dir)
    missing: list[str] = []
    for dialogue in dialogues:
        for turn in dialogue.turns:
            profile = dialogue.speaker(turn.speaker_id)
            rate, pitch = backend._speaker_params(profile)
            voices = [profile.voice]
            fallback = backend.fallback_voices.get(profile.voice)
            if fallback and fallback not in voices:
                voices.append(fallback)
            found = False
            for voice in voices:
                key = backend._key(turn.text, voice, rate, pitch)
                if (cache_dir / f"{key}.npy").is_file() and (cache_dir / f"{key}.json").is_file():
                    found = True
                    break
            if not found:
                missing.append(f"{dialogue.dialogue_id}/{turn.turn_id}")
    return missing


def _check_gold_times(dialogue: Any, record: dict[str, Any]) -> None:
    expected = {item["item_id"]: item for item in record.get("gold_spans", [])}
    for gold in dialogue.gold:
        saved = expected.get(gold.item_id)
        if saved is None:
            raise ReviewPackError(f"{record['dialogue_id']}: gold_spans에 {gold.item_id}가 없습니다.")
        for field in ("time_start", "time_end"):
            actual = getattr(gold, field)
            observed = saved.get(field)
            if actual is None or observed is None or not math.isclose(
                float(actual), float(observed), abs_tol=0.001
            ):
                raise ReviewPackError(
                    f"{record['dialogue_id']}/{gold.item_id}: {field} 재생성 시간이 다릅니다 "
                    f"(generated={actual}, raw={observed})"
                )


def _as_intervals(record: dict[str, Any]) -> list[RedactionInterval]:
    intervals: list[RedactionInterval] = []
    for raw in record.get("intervals") or []:
        try:
            intervals.append(
                RedactionInterval(
                    start=float(raw["start"]),
                    end=float(raw["end"]),
                    method=str(raw.get("method", "silence")),
                    kind=str(raw.get("kind", "detection")),
                    normalized=bool(raw.get("normalized", False)),
                    is_number=bool(raw.get("is_number", False)),
                    source_text=str(raw.get("source_text", "")),
                    category=str(raw.get("category", "")),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ReviewPackError(
                f"{record.get('dialogue_id')}/{record.get('condition')}: intervals 파싱 실패: {raw!r}"
            ) from exc
    return intervals


def _redact_from_record(
    audio: np.ndarray,
    sr: int,
    dialogue: Any,
    condition: str,
    record: dict[str, Any],
    config: dict[str, Any],
    seed: int,
) -> np.ndarray:
    redaction_cfg = config.get("redaction") or {}
    method = str(redaction_cfg.get("method", "silence"))
    # raw.jsonl의 intervals는 이미 pipeline의 정규화·병합까지 끝난 결과다.
    # 다시 length_normalization을 적용하면 구간이 두 번 변하므로 None으로 둔다.
    redacted, _ = redact_audio(
        audio,
        sr,
        _as_intervals(record),
        method=method,
        seed=_interval_seed(seed, dialogue.dialogue_id, condition),
    )
    return redacted


def _replay_audio(
    base_audio: np.ndarray,
    sr: int,
    dialogue: Any,
    condition: str,
    record: dict[str, Any],
    config: dict[str, Any],
    seed: int,
) -> np.ndarray:
    redacted = _redact_from_record(base_audio, sr, dialogue, condition, record, config, seed)
    if condition == "C":
        return redacted
    if condition != "D1":
        raise ReviewPackError(f"지원하지 않는 review pack 조건: {condition}")
    anonymizer = build_anonymizer(config.get("vc") or {})
    rng = np.random.default_rng(_interval_seed(seed, dialogue.dialogue_id, condition))
    segment_bounds = [(turn.start, turn.end) for turn in dialogue.turns]
    return np.asarray(
        anonymizer.process(redacted, sr, rng=rng, segment_bounds=segment_bounds),
        dtype=np.float32,
    )


def _marked_script(dialogue: Any) -> str:
    lines: list[str] = []
    gold_by_turn: dict[str, list[Any]] = {}
    for gold in dialogue.gold:
        gold_by_turn.setdefault(gold.turn_id, []).append(gold)
    for turn in dialogue.turns:
        text = turn.text
        for gold in sorted(gold_by_turn.get(turn.turn_id, []), key=lambda item: item.char_start, reverse=True):
            if text[gold.char_start:gold.char_end] != gold.surface:
                raise ReviewPackError(
                    f"{dialogue.dialogue_id}/{gold.item_id}: 대본 gold 표면형이 char span과 다릅니다."
                )
            marker = f"[{gold.category.value}/{gold.subtype}: {gold.surface}]"
            text = text[:gold.char_start] + marker + text[gold.char_end:]
        lines.append(f"{turn.role}: {text}")
    return "\n".join(lines) + "\n"


def _leak_map(record: dict[str, Any], dialogue_id: str, condition: str) -> dict[str, dict[str, Any]]:
    leaks = record.get("leaks")
    if not isinstance(leaks, list):
        raise ReviewPackError(f"{dialogue_id}/{condition}: leaks가 없습니다.")
    result: dict[str, dict[str, Any]] = {}
    for leak in leaks:
        if not isinstance(leak, dict) or not leak.get("item_id"):
            raise ReviewPackError(f"{dialogue_id}/{condition}: 잘못된 leak 항목: {leak!r}")
        result[str(leak["item_id"])] = leak
    return result


def _remaining(gold: Any, leak: dict[str, Any]) -> tuple[int, str]:
    matched_len = int(leak.get("matched_len", 0) or 0)
    if bool(leak.get("is_number", gold.is_number)):
        return matched_len, str(leak.get("restored_digits", "") or "")
    if leak.get("leak_type") == "full":
        return matched_len, gold.surface
    return matched_len, ""


def _write_items(
    path: Path,
    dialogue: Any,
    records: dict[str, dict[str, Any]],
) -> None:
    condition_names = ("rule_C", "llm_C", "llm_D1")
    leak_maps = {
        name: _leak_map(records[name], dialogue.dialogue_id, name) for name in condition_names
    }
    fieldnames = [
        "item_id",
        "category",
        "subtype",
        "surface",
        "time_start",
        "time_end",
    ]
    for name in condition_names:
        fieldnames.extend((f"{name}_leak_type", f"{name}_remaining_chars", f"{name}_remaining_text"))

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for gold in dialogue.gold:
            row: dict[str, Any] = {
                "item_id": gold.item_id,
                "category": gold.category.value,
                "subtype": gold.subtype,
                "surface": gold.surface,
                "time_start": gold.time_start,
                "time_end": gold.time_end,
            }
            for name in condition_names:
                try:
                    leak = leak_maps[name][gold.item_id]
                except KeyError as exc:
                    raise ReviewPackError(
                        f"{dialogue.dialogue_id}/{name}: {gold.item_id} leak가 없습니다."
                    ) from exc
                leak_type = str(leak.get("leak_type", ""))
                if leak_type not in {"none", "partial", "full"}:
                    raise ReviewPackError(
                        f"{dialogue.dialogue_id}/{name}/{gold.item_id}: "
                        f"잘못된 leak_type={leak_type!r}"
                    )
                remaining_chars, remaining_text = _remaining(gold, leak)
                row[f"{name}_leak_type"] = leak_type
                row[f"{name}_remaining_chars"] = remaining_chars
                row[f"{name}_remaining_text"] = remaining_text
            writer.writerow(row)


def _write_text(path: Path, text: str | None) -> None:
    path.write_text(text or "", encoding="utf-8")


def _write_readme(
    path: Path,
    split: str,
    dialogue_ids: list[str],
    rule: RunData,
    llm: RunData,
    verification: str,
) -> None:
    path.write_text(
        "\n".join(
            [
                "# 검수용 음성·전사 묶음",
                "",
                "이 폴더는 기존 실행 기록만 읽어 만든 검수용 사본입니다. "
                "대본과 값은 실험 저장소의 100% 허구 합성 자료입니다.",
                "",
                f"- split: `{split}`",
                f"- 대화 수: {len(dialogue_ids)}",
                f"- 규칙 run: `{rule.path}`",
                f"- LLM run: `{llm.path}`",
                "- export 중 탐지기·파이프라인 ASR·LLM은 재실행하지 않았습니다.",
                f"- C_llm.wav 재생성 확인: **{verification}**",
                "",
                "## 대화 폴더",
                "",
                "- `script.txt`: 원래 대본. 골드 비식별 대상은 "
                "`[범주/세부: 원문]` 형식으로 표시했습니다. 줄 앞의 `agent`/`customer`는 화자입니다.",
                "- `stt_A_원본.txt`: 조건 A의 저장된 eval ASR 전사(변경 전 STT).",
                "- `stt_C_rule.txt`: 규칙 탐지 run의 조건 C eval ASR 전사.",
                "- `stt_C_llm.txt`: LLM 탐지 run의 조건 C eval ASR 전사.",
                "- `stt_D1_llm.txt`: LLM 탐지 run의 조건 D1 eval ASR 전사.",
                "- `items.csv`: 골드별 범주·세부·원문·시각과 세 조건의 `leak_type` "
                "및 잔존 글자. `remaining_text`는 숫자 항목의 저장된 잔존 숫자열, "
                "문자 항목의 full 누출 원문이며, none이면 비워 둡니다. "
                "`remaining_chars`는 raw judgment의 matched_len입니다.",
                "- `A.wav`: 원본 TTS.",
                "- `C_rule.wav`: 규칙 run의 raw intervals로 제거한 음성.",
                "- `C_llm.wav`: LLM run의 raw intervals로 제거한 음성.",
                "- `D1_llm.wav`: LLM run의 raw intervals로 제거한 뒤, manifest의 VC 설정과 "
                "seed로 McAdams 변환한 음성.",
                "",
                "## 읽는 법",
                "",
                "1. `script.txt`에서 대괄호가 골드 대상의 위치와 원문입니다.",
                "2. 네 개의 STT 파일을 나란히 비교해 제거 전후의 전사를 확인합니다.",
                "3. `items.csv`에서 `none`은 해당 골드가 eval ASR에서 복원되지 않은 상태, "
                "`partial`은 숫자·금액의 일부 복원, `full`은 전면 복원입니다.",
                "4. WAV는 원본 실행의 TTS 캐시와 raw.jsonl의 저장 interval을 사용해 만들었습니다. "
                "C_llm WAV는 large-v3-turbo/int8 eval ASR로 저장 전사와 일치하는지도 확인했습니다.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _verify_first(
    pack_dialogue_dir: Path,
    record: dict[str, Any],
    config: dict[str, Any],
    dialogue: Any,
    memory_audio: np.ndarray,
    memory_sr: int,
) -> str:
    eval_cfg = dict((config.get("asr") or {}).get("eval") or {})
    if (
        eval_cfg.get("backend") != "faster_whisper"
        or eval_cfg.get("model") != "large-v3-turbo"
        or eval_cfg.get("compute_type") != "int8"
    ):
        raise ReviewPackError(
            "eval ASR 설정이 large-v3-turbo/int8가 아닙니다: "
            f"{eval_cfg!r}"
        )
    backend = build_asr_backend(eval_cfg, ROOT, name="review_eval")
    try:
        memory_text = backend.transcribe(memory_audio, memory_sr).text
    except Exception as exc:
        raise ReviewPackError(
            f"메모리 float32 C_llm eval ASR 실행 실패: {type(exc).__name__}: {exc}"
        ) from exc
    expected = str(record.get("eval_asr_text") or "")
    if memory_text != expected:
        (pack_dialogue_dir.parent / "verification.md").write_text(
            "\n".join(
                [
                    "# C_llm.wav 재생성 검증",
                    "",
                    "## 확인 1 — 메모리 float32 재생성 일치",
                    "",
                    "**실패**: raw.jsonl의 `eval_asr_text`와 글자 그대로 다릅니다.",
                    "",
                    "### raw.jsonl 전사",
                    "```text",
                    expected,
                    "```",
                    "",
                    "### 메모리 float32 eval ASR 전사",
                    "```text",
                    memory_text,
                    "```",
                    "",
                    "확인 2는 확인 1 실패로 실행하지 않았습니다.",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        raise ReproductionMismatch(
            "메모리 float32 C_llm 재생성 검증 중단: eval ASR 전사가 일치하지 않습니다. "
            f"dialogue={record.get('dialogue_id')}, raw={expected!r}, "
            f"regenerated={memory_text!r}"
        )

    try:
        file_audio, file_sr = read_wav(pack_dialogue_dir / "C_llm.wav")
        file_asr = backend.transcribe(file_audio, file_sr)
        file_text = file_asr.text
    except Exception as exc:
        raise ReviewPackError(
            f"C_llm.wav 파일 확인용 eval ASR 실행 실패: {type(exc).__name__}: {exc}"
        ) from exc

    raw_types: dict[str, str] = {}
    for leak in record.get("leaks") or []:
        item_id = str(leak.get("item_id", ""))
        if not item_id or item_id in raw_types:
            raise ReviewPackError(
                f"{record.get('dialogue_id')}: raw.jsonl leaks에 중복/빈 item_id가 있습니다."
            )
        raw_types[item_id] = str(leak.get("leak_type", ""))
    recomputed_types = {
        gold.item_id: judge_leak(gold, file_asr).leak_type
        for gold in dialogue.gold
    }
    leak_mismatches = [
        {
            "item_id": item_id,
            "raw": raw_types.get(item_id, "<missing>"),
            "recomputed": recomputed_types.get(item_id, "<missing>"),
        }
        for item_id in sorted(set(raw_types) | set(recomputed_types))
        if raw_types.get(item_id, "<missing>") != recomputed_types.get(item_id, "<missing>")
    ]

    text_match = file_text == expected
    diff = "".join(
        difflib.unified_diff(
            [line + "\n" for line in expected.splitlines()],
            [line + "\n" for line in file_text.splitlines()],
            fromfile="raw.jsonl eval_asr_text",
            tofile="C_llm.wav eval ASR",
        )
    )
    leak_result = "일치" if not leak_mismatches else "불일치"
    file_result = "일치" if text_match else "전사 불일치(계속 진행)"
    report_lines = [
        "# C_llm.wav 재생성 검증",
        "",
        "## 확인 1 — 메모리 float32 재생성 일치",
        "",
        "**일치**: WAV로 쓰기 전 메모리의 float32 C_llm 음성을 eval ASR로 "
        "받아 적은 결과가 raw.jsonl과 글자 그대로 같습니다.",
        "",
        "### raw.jsonl 전사",
        "```text",
        expected,
        "```",
        "",
        "### 메모리 float32 eval ASR 전사",
        "```text",
        memory_text,
        "```",
        "",
        "## 확인 2 — 저장 WAV 파일 확인",
        "",
        f"- 파일 전사: **{file_result}**",
        f"- gold별 leak_type 재계산: **{leak_result}**",
        "",
        "### raw.jsonl 전사",
        "```text",
        expected,
        "```",
        "",
        "### C_llm.wav eval ASR 전사",
        "```text",
        file_text,
        "```",
        "",
        "### 두 전사의 unified diff",
        "```diff",
        diff or "(차이 없음)",
        "```",
        "",
        "### gold별 leak_type 비교",
        "```text",
        json.dumps(
            leak_mismatches or [{"status": "all matched"}],
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
    ]
    (pack_dialogue_dir.parent / "verification.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )
    if leak_mismatches:
        raise ReproductionMismatch(
            "C_llm.wav 파일 확인에서 gold별 leak_type가 raw.jsonl과 다릅니다. "
            f"dialogue={record.get('dialogue_id')}, mismatches={leak_mismatches!r}"
        )
    if text_match:
        return "확인 1 일치; 확인 2 전사·leak_type 일치"
    return "확인 1 일치; 확인 2 전사 불일치(누출 판정 일치)"


def export_review_pack(
    run_dirs: list[str | Path],
    *,
    split: str = "test",
    dialogues: str = "3",
    out: str | Path = ROOT / "runs" / "review_pack",
    verify_eval: bool = True,
) -> tuple[Path, dict[str, dict[str, dict[str, int]]]]:
    """검수 묶음을 만들고 ``(출력 경로, 대화별 누출 요약)``을 반환한다."""
    if split not in {"train", "test"}:
        raise ReviewPackError("--split은 train 또는 test여야 합니다.")
    rule, llm = _classify_runs(run_dirs)
    _check_replay_compatibility(rule, llm)
    dialogue_ids = _selected_dialogue_ids(rule, split, dialogues)
    generated = _generate_dialogues(split, dialogue_ids, rule.seed)

    out_path = Path(out)
    if not out_path.is_absolute():
        out_path = (ROOT / out_path).resolve()
    if out_path.exists() and any(out_path.iterdir()):
        raise ReviewPackError(f"--out이 이미 비어 있지 않습니다: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    staging = out_path.parent / f".{out_path.name}.tmp-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()

    try:
        cfg = rule.config
        sr = int(_setting(cfg, "audio.sample_rate") or 16000)
        turn_gap_s = float(_setting(cfg, "audio.turn_gap_s") or 0.35)
        tts_backend = build_tts_backend(cfg.get("tts") or {}, ROOT)
        missing_cache = _edge_cache_missing(tts_backend, list(generated.values()))
        if missing_cache:
            raise ReviewPackError(
                "TTS 캐시가 없어 네트워크 합성을 하지 않고 중단합니다: "
                + ", ".join(missing_cache[:10])
            )

        # TTS 캐시만 사용해 원본 대화를 재생성한다.
        base_audio: dict[str, np.ndarray] = {}
        for dialogue_id in dialogue_ids:
            dialogue = generated[dialogue_id]
            a_record = _record(rule, split, dialogue_id, "A")
            synthesized = synthesize_dialogue(dialogue, tts_backend, sr=sr, turn_gap_s=turn_gap_s)
            _check_gold_times(dialogue, a_record)
            if not math.isclose(float(a_record.get("duration", 0.0)), synthesized.duration, abs_tol=0.01):
                raise ReviewPackError(
                    f"{dialogue_id}: TTS duration이 raw 기록과 다릅니다 "
                    f"(generated={synthesized.duration}, raw={a_record.get('duration')})"
                )
            base_audio[dialogue_id] = np.asarray(synthesized.audio, dtype=np.float32)

        verification = "검증하지 않음"
        summary: dict[str, dict[str, dict[str, int]]] = {}
        for index, dialogue_id in enumerate(dialogue_ids):
            dialogue = generated[dialogue_id]
            dialogue_dir = staging / dialogue_id
            dialogue_dir.mkdir()
            a_record = _record(rule, split, dialogue_id, "A")
            rule_c = _record(rule, split, dialogue_id, "C")
            llm_c = _record(llm, split, dialogue_id, "C")
            llm_d1 = _record(llm, split, dialogue_id, "D1")
            selected_records = {"rule_C": rule_c, "llm_C": llm_c, "llm_D1": llm_d1}

            _write_text(dialogue_dir / "script.txt", _marked_script(dialogue))
            _write_text(dialogue_dir / "stt_A_원본.txt", a_record.get("eval_asr_text"))
            _write_text(dialogue_dir / "stt_C_rule.txt", rule_c.get("eval_asr_text"))
            _write_text(dialogue_dir / "stt_C_llm.txt", llm_c.get("eval_asr_text"))
            _write_text(dialogue_dir / "stt_D1_llm.txt", llm_d1.get("eval_asr_text"))
            _write_items(dialogue_dir / "items.csv", dialogue, selected_records)

            base = base_audio[dialogue_id]
            write_wav(dialogue_dir / "A.wav", base, sr)
            write_wav(
                dialogue_dir / "C_rule.wav",
                _replay_audio(base, sr, dialogue, "C", rule_c, rule.config, rule.seed),
                sr,
            )
            c_llm_audio = _replay_audio(base, sr, dialogue, "C", llm_c, llm.config, llm.seed)
            write_wav(
                dialogue_dir / "C_llm.wav",
                c_llm_audio,
                sr,
            )
            write_wav(
                dialogue_dir / "D1_llm.wav",
                _replay_audio(base, sr, dialogue, "D1", llm_d1, llm.config, llm.seed),
                sr,
            )

            if index == 0 and verify_eval:
                verification = _verify_first(
                    dialogue_dir,
                    llm_c,
                    llm.config,
                    dialogue,
                    c_llm_audio,
                    sr,
                )

            summary[dialogue_id] = {}
            for name, record in selected_records.items():
                leaks = record.get("leaks") or []
                counts = {"total": 0, "full": 0, "partial": 0}
                for leak in leaks:
                    counts["total"] += int(str(leak.get("leak_type", "none")) != "none")
                    if leak.get("leak_type") == "full":
                        counts["full"] += 1
                    elif leak.get("leak_type") == "partial":
                        counts["partial"] += 1
                summary[dialogue_id][name] = counts

        _write_readme(staging / "README.md", split, dialogue_ids, rule, llm, verification)
        os.replace(staging, out_path)
        return out_path, summary
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        action="append",
        nargs="+",
        required=True,
        help="입력 run 디렉터리. 한 옵션 뒤에 여러 개를 쓰거나 옵션을 반복한다.",
    )
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument(
        "--dialogues",
        default="3",
        help="앞에서 고를 대화 수(기본 3) 또는 all",
    )
    parser.add_argument("--out", default=str(ROOT / "runs" / "review_pack"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    run_dirs = [path for group in args.run_dir for path in group]
    try:
        output, summary = export_review_pack(
            run_dirs,
            split=args.split,
            dialogues=args.dialogues,
            out=args.out,
        )
    except ReproductionMismatch as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 2
    except ReviewPackError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    print(f"review pack: {output}")
    for dialogue_id, conditions in summary.items():
        rendered = ", ".join(
            f"{condition}={counts['total']} (full={counts['full']}, partial={counts['partial']})"
            for condition, counts in conditions.items()
        )
        print(f"{dialogue_id}: {rendered}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
