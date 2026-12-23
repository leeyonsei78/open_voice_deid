"""실행 CLI: paired 조건 실험 → 원시 기록(JSONL) · metrics.csv · report.md

    python -m voicedeid.run_experiment --config configs/smoke.yaml
    python -m voicedeid.run_experiment --config configs/pilot_local_pc.yaml --out runs/pilot_001

- 모든 대본·음성은 100% 허구(합성)다. 실제 상담 음성·실제 개인정보는 쓰지 않는다.
- test split 대화에서 지표(L1·R1·E1·O1·U1·U2·S1)를 계산하고,
  train split 대화는 U2 분류기 학습과 semi-informed 공격자 적합에만 쓴다.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as _dt
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

from .asr import build_asr_backend
from .conditions import Services, run_condition
from .detect import DeidTargetDetector
from .manifest import (
    RunManifest,
    code_hash,
    collect_model_infos,
    enrich_model_infos,
    environment_info,
    git_info,
    now_iso,
    protocol_hash,
    sha256_file,
)
from .metrics import (
    KeywordClassifier,
    TfidfCentroidClassifier,
    apply_projection,
    bootstrap_eer_ci,
    build_embedder,
    build_trials,
    classify_leak_cause,
    cluster_bootstrap_mean_ci,
    compute_o1,
    compute_u1,
    detection_matches_gold,
    fit_lda_projection,
    fit_plda_backend,
    build_plda_trials,
    holm_adjust,
    judge_leak,
    paired_bootstrap_eer_diff,
    paired_cluster_bootstrap_diff,
)
from .schema import (
    CATEGORY_KO,
    Category,
    Dialogue,
    RunRecord,
    canonical_json,
    dumps,
    get_condition,
    to_jsonable,
)
from .scripts_gen import generate_split
from .tts import build_tts_backend, read_wav, synthesize_dialogue
from .vc import build_anonymizer
from .zeroth_adapter import build_zeroth_splits

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> tuple[dict, Path, Path]:
    p = Path(path)
    if not p.exists():
        alt = ROOT / path
        if alt.exists():
            p = alt
        else:
            raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {path}")
    p = p.resolve()
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    return cfg, ROOT, p


def _resolve(cfg_val: str | None, root: Path, default: str) -> Path:
    p = Path(cfg_val or default)
    return p if p.is_absolute() else root / p


# ---------------------------------------------------------------------------
# 임베딩 추출
# ---------------------------------------------------------------------------
def extract_utterance_embeddings(audio: np.ndarray, sr: int, dialogue: Dialogue, embedder, min_active_frac: float = 0.15):
    """turn 마다 임베딩 추출. 제거가 심해 유성 구간이 거의 없는 turn 은 건너뜃다."""
    out = []
    for turn in dialogue.turns:
        s = max(0, int(round(turn.start * sr)))
        e = min(len(audio), int(round(turn.end * sr)))
        if e - s < 160:
            continue
        seg = audio[s:e]
        # 25ms 블록 RMS 기준 유성 블록 비율
        nblk = len(seg) // 400
        if nblk < 1:
            continue
        blk = seg[: nblk * 400].reshape(nblk, 400)
        active_frac = float(np.mean(np.sqrt(np.mean(blk.astype(np.float64) ** 2, axis=1)) > 0.01))
        if active_frac < min_active_frac:
            continue
        vec = embedder.embed(seg, sr)
        out.append((turn.turn_id, turn.speaker_id, vec))
    return out


def _record_key(record: RunRecord) -> tuple[str, str, str]:
    return record.split, record.dialogue_id, record.condition


def _embedding_key(row: dict) -> tuple[str, str, str, str, str]:
    return (
        row["split"], row["condition"], row["dialogue_id"],
        row["turn_id"], row["speaker_id"],
    )


def _empty_llm_stats() -> dict:
    return {
        "calls": 0,
        "failures": 0,
        "timeouts": 0,
        "thinking_responses": 0,
        "empty_response_body": 0,
        "empty_items": 0,
        "empty_responses": 0,
        "call_durations_s": [],
        "duration_s_total": 0.0,
        "duration_s_mean": 0.0,
        "located_candidates": 0,
        "unlocated_candidates": 0,
        "added_candidates": 0,
    }


def _summarize_llm_events(events: list[dict]) -> dict:
    out = _empty_llm_stats()
    for event in events:
        out["calls"] += 1
        out["failures"] += int(bool(event.get("failure", False)))
        out["timeouts"] += int(bool(event.get("timed_out", False)))
        out["thinking_responses"] += int(bool(event.get("thinking_response", False)))
        empty_kind = event.get("empty_kind")
        out["empty_response_body"] += int(empty_kind == "response_empty")
        out["empty_items"] += int(empty_kind == "items_empty")
        out["empty_responses"] += int(empty_kind in ("response_empty", "items_empty"))
        out["located_candidates"] += int(event.get("located_candidates", 0) or 0)
        out["unlocated_candidates"] += int(event.get("unlocated_candidates", 0) or 0)
        out["call_durations_s"].append(round(float(event.get("duration_s", 0.0) or 0.0), 6))
    out["duration_s_total"] = round(sum(out["call_durations_s"]), 6)
    out["duration_s_mean"] = round(
        out["duration_s_total"] / out["calls"], 6
    ) if out["calls"] else 0.0
    return out


def _merge_llm_stats(left: dict | None, right: dict | None) -> dict:
    out = _empty_llm_stats()
    for stats in (left or {}, right or {}):
        out["calls"] += int(stats.get("calls", 0) or 0)
        out["failures"] += int(stats.get("failures", 0) or 0)
        out["timeouts"] += int(stats.get("timeouts", 0) or 0)
        out["thinking_responses"] += int(stats.get("thinking_responses", 0) or 0)
        out["empty_response_body"] += int(stats.get("empty_response_body", 0) or 0)
        out["empty_items"] += int(stats.get("empty_items", 0) or 0)
        out["empty_responses"] += int(stats.get("empty_responses", 0) or 0)
        out["located_candidates"] += int(stats.get("located_candidates", 0) or 0)
        out["unlocated_candidates"] += int(stats.get("unlocated_candidates", 0) or 0)
        out["added_candidates"] += int(stats.get("added_candidates", 0) or 0)
        out["call_durations_s"].extend(
            round(float(value), 6) for value in (stats.get("call_durations_s") or [])
        )
    out["duration_s_total"] = round(sum(out["call_durations_s"]), 6)
    out["duration_s_mean"] = round(
        out["duration_s_total"] / out["calls"], 6
    ) if out["calls"] else 0.0
    return out


def _aggregate_llm_stats(records: list[RunRecord]) -> dict:
    total = _empty_llm_stats()
    by_record: dict[str, dict] = {}
    for record in records:
        stats = _merge_llm_stats(None, getattr(record, "llm_stats", None))
        key = f"{record.split}::{record.dialogue_id}::{record.condition}"
        by_record[key] = stats
        total = _merge_llm_stats(total, stats)
    total["by_record"] = by_record
    return total


class _ProgressState:
    """조건 단위 커밋 상태.

    임베딩 추출까지 성공하기 전에는 아무 공유 상태도 변경하지 않는다.
    따라서 임베딩 단계에서 재시도되어도 raw/transcript/embedding 행이
    중복되지 않는다.
    """

    def __init__(self) -> None:
        self.records: list[RunRecord] = []
        self._record_keys: set[tuple[str, str, str]] = set()
        self.transcripts: dict[str, dict[str, dict[str, str]]] = {}
        self.embs: dict[str, dict[str, list]] = {}
        self.embedding_rows: list[dict] = []
        self._embedding_keys: set[tuple[str, str, str, str, str]] = set()

    @classmethod
    def load(cls, out_dir: Path) -> "_ProgressState":
        state = cls()
        raw_path = out_dir / "raw.jsonl"
        if raw_path.exists():
            for line_no, line in enumerate(raw_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    record = RunRecord(**json.loads(line))
                except Exception as exc:
                    raise ValueError(f"resume raw.jsonl {line_no}행 파싱 실패: {exc}") from exc
                key = _record_key(record)
                if key in state._record_keys:
                    raise ValueError(f"resume raw.jsonl 중복 조건: {key}")
                state._record_keys.add(key)
                state.records.append(record)
                state.transcripts.setdefault(record.split, {}).setdefault(record.condition, {})[
                    record.dialogue_id
                ] = record.eval_asr_text or ""
        embedding_path = out_dir / "embeddings.jsonl"
        if embedding_path.exists():
            for line_no, line in enumerate(embedding_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    key = _embedding_key(row)
                except Exception as exc:
                    raise ValueError(f"resume embeddings.jsonl {line_no}행 파싱 실패: {exc}") from exc
                if key in state._embedding_keys:
                    raise ValueError(f"resume embeddings.jsonl 중복 행: {key}")
                state._embedding_keys.add(key)
                state.embedding_rows.append(row)
        state._rebuild_embeddings()
        return state

    def _upsert_record(self, record: RunRecord) -> None:
        key = _record_key(record)
        if key in self._record_keys:
            for index, previous in enumerate(self.records):
                if _record_key(previous) == key:
                    self.records[index] = record
                    break
        else:
            self._record_keys.add(key)
            self.records.append(record)

    def _replace_embedding_rows(
        self,
        condition_key: tuple[str, str, str],
        rows: list[dict],
    ) -> None:
        self.embedding_rows[:] = [
            row for row in self.embedding_rows
            if (row["split"], row["dialogue_id"], row["condition"]) != (
                condition_key[0], condition_key[1], condition_key[2],
            )
        ]
        seen: set[tuple[str, str, str, str, str]] = set()
        for row in rows:
            key = _embedding_key(row)
            if key in seen:
                raise ValueError(f"조건 내부 임베딩 중복: {key}")
            seen.add(key)
        self.embedding_rows.extend(rows)
        self._embedding_keys = {_embedding_key(row) for row in self.embedding_rows}

    def _rebuild_embeddings(self) -> None:
        self.embs.clear()
        for row in self.embedding_rows:
            self.embs.setdefault(row["split"], {}).setdefault(row["condition"], []).append(
                (
                    row["turn_id"],
                    row["speaker_id"],
                    np.asarray(row["vector"], dtype=np.float32),
                )
            )

    def commit_success(
        self,
        record: RunRecord,
        eval_text: str,
        extracted: list[tuple[str, str, np.ndarray]],
    ) -> None:
        rows = []
        for turn_id, speaker_id, vector in extracted:
            vec = np.asarray(vector, dtype=np.float32).reshape(-1)
            rows.append({
                "split": record.split,
                "condition": record.condition,
                "dialogue_id": record.dialogue_id,
                "turn_id": turn_id,
                "speaker_id": speaker_id,
                "dim": int(vec.size),
                "vector": vec.tolist(),
            })
        self._upsert_record(record)
        self.transcripts.setdefault(record.split, {}).setdefault(record.condition, {})[
            record.dialogue_id
        ] = eval_text
        self._replace_embedding_rows(_record_key(record), rows)
        self._rebuild_embeddings()

    def commit_failure(self, record: RunRecord) -> None:
        self._upsert_record(record)
        self.transcripts.setdefault(record.split, {}).setdefault(record.condition, {})[
            record.dialogue_id
        ] = ""
        self._replace_embedding_rows(_record_key(record), [])
        self._rebuild_embeddings()


def _write_jsonl_atomic(path: Path, rows: list[dict | RunRecord]) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(dumps(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _persist_progress(out_dir: Path, state: _ProgressState) -> None:
    # embeddings를 먼저 저장한다. raw.jsonl에 성공 조건이 보이는 시점에는
    # 대응 임베딩도 이미 존재하도록 해 resume 중 부분 커밋을 안전하게 한다.
    _write_jsonl_atomic(out_dir / "embeddings.jsonl", state.embedding_rows)
    _write_jsonl_atomic(out_dir / "raw.jsonl", state.records)


def _save_manifest_pair(manifest: RunManifest, out_dir: Path) -> None:
    """기존 manifest와 운영용 별칭을 동시에 갱신한다."""
    manifest.save(out_dir / "manifest.json")
    manifest.save(out_dir / "run_manifest.json")


def _limit_zeroth_by_speaker(dialogues: list[Dialogue], limit_speakers: int) -> list[Dialogue]:
    """Keep all utterances for the first N speakers in a Zeroth split."""
    selected: list[str] = []
    for dialogue in dialogues:
        speaker_id = dialogue.speakers[0].speaker_id
        if speaker_id not in selected and len(selected) < limit_speakers:
            selected.append(speaker_id)
    return [
        dialogue for dialogue in dialogues
        if dialogue.speakers[0].speaker_id in selected
    ]


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def run_experiment(config_path: str | Path, out_override: str | None = None, run_id: str | None = None,
                   limit_dialogues: int | None = None, verbose: bool = True,
                   resume: bool = False, vc_alpha: float | None = None) -> Path:
    cfg, root, cfg_path = load_config(config_path)
    if vc_alpha is not None:
        cfg = copy.deepcopy(cfg)
        cfg.setdefault("vc", {})["alpha"] = float(vc_alpha)
    seed = int(cfg.get("seed", 0))
    runs_dir = _resolve(out_override or cfg.get("runs_dir", "runs"), root, "runs")
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    rid = run_id or f"{cfg.get('run_name', 'run')}_{stamp}"
    out_dir = runs_dir / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    llm_calls_path = out_dir / "llm_calls.jsonl"
    if not llm_calls_path.exists():
        llm_calls_path.touch()
    resolved_config = canonical_json(cfg)
    if resume:
        resolved_path = out_dir / "config_resolved.json"
        if not resolved_path.exists():
            raise FileNotFoundError(f"resume 설정 기록이 없습니다: {resolved_path}")
        if resolved_path.read_text(encoding="utf-8") != resolved_config:
            raise ValueError("resume 설정이 기존 config_resolved.json과 다릅니다")
        progress = _ProgressState.load(out_dir)
    else:
        if (out_dir / "raw.jsonl").exists() or (out_dir / "embeddings.jsonl").exists():
            raise FileExistsError(f"기존 run입니다. 이어 하려면 --resume을 사용하세요: {out_dir}")
        progress = _ProgressState()
    (out_dir / "config_resolved.json").write_text(resolved_config, encoding="utf-8")
    previous_events: list[dict] = []
    prior_manifest_path = out_dir / "run_manifest.json"
    if resume and prior_manifest_path.exists():
        try:
            prior = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
            if isinstance(prior.get("operational_events"), list):
                previous_events = prior["operational_events"]
        except Exception:
            previous_events = []

    cond_ids: list[str] = list(cfg.get("conditions", ["A", "B", "C", "D1", "D2", "S"]))
    conditions = [get_condition(c) for c in cond_ids]

    data_cfg = cfg.get("data", {})
    n_train = int(data_cfg.get("n_train", 0))
    n_test = int(data_cfg.get("n_test", 12))
    source_meta: dict = {}
    if data_cfg.get("source") == "zeroth_korean":
        zeroth_root = _resolve(data_cfg.get("zeroth_dir", "data/zeroth"), root, "data/zeroth")
        dialogues_train, dialogues_test, source_meta = build_zeroth_splits(
            zeroth_root,
            n_speakers=int(data_cfg.get("n_speakers", 20)),
            n_enroll_utts=int(data_cfg.get("n_enroll_utts", 2)),
            n_test_utts=int(data_cfg.get("n_test_utts", 2)),
            seed=seed,
        )
        n_train, n_test = len(dialogues_train), len(dialogues_test)
        if limit_dialogues:
            # Zeroth의 각 Dialogue는 한 화자의 단일 발화다. 단순히 앞의
            # N개 발화만 자르면 한 화자만 남아 S1 negative pair가 사라진다.
            # 따라서 Zeroth smoke에서는 --limit N을 split별 화자 수로
            # 적용하여, 선택 화자의 등록·시험 발화를 모두 유지한다.
            dialogues_train = _limit_zeroth_by_speaker(dialogues_train, limit_dialogues)
            dialogues_test = _limit_zeroth_by_speaker(dialogues_test, limit_dialogues)
            n_train, n_test = len(dialogues_train), len(dialogues_test)
    else:
        if limit_dialogues:
            n_test = min(n_test, limit_dialogues)
            n_train = min(n_train, limit_dialogues)
        dialogues_train = generate_split("train", n_train, seed) if n_train > 0 else []
        dialogues_test = generate_split("test", n_test, seed) if n_test > 0 else []
    all_dialogues = {"train": dialogues_train, "test": dialogues_test}

    # 백엔드
    tts = None if data_cfg.get("source") == "zeroth_korean" else build_tts_backend(cfg.get("tts", {}), root)
    asr_cfg = cfg.get("asr", {})
    pipeline_asr = build_asr_backend(asr_cfg.get("pipeline", {"backend": "mock"}), root, name="pipeline")
    eval_asr_backend = build_asr_backend(asr_cfg.get("eval", {"backend": "mock"}), root, name="eval")
    detector = DeidTargetDetector(cfg.get("detection", {}))
    anonymizer = build_anonymizer(cfg.get("vc", {}))
    embedder = build_embedder(cfg.get("embedding", {}), root)

    red_cfg = cfg.get("redaction", {})
    services = Services(
        pipeline_asr=pipeline_asr,
        detector=detector,
        anonymizer=anonymizer,
        redaction_method=red_cfg.get("method", "silence"),
        length_norm=red_cfg.get("length_normalization", {"enabled": True, "duration_s": 1.2}),
        base_seed=seed,
        vc_segment_by_turn=bool(cfg.get("vc", {}).get("segment_by_turn", True)),
    )
    sr = int(cfg.get("audio", {}).get("sample_rate", 16000))
    turn_gap_s = float(cfg.get("audio", {}).get("turn_gap_s", 0.35))

    manifest = RunManifest(
        run_id=rid,
        created_at=now_iso(),
        config_path=str(cfg_path),
        config=cfg,
        protocol_hash=protocol_hash(cfg),
        code_hash=code_hash(),
        git=git_info(root),
        environment=environment_info(),
        models=collect_model_infos({
            "tts": tts, "asr_pipeline": pipeline_asr, "asr_eval": eval_asr_backend,
            "detector": detector, "anonymizer": anonymizer, "embedder": embedder,
        }),
        seed=seed,
        actual_data={
            "n_train": n_train,
            "n_test": n_test,
            "limit": limit_dialogues,
        },
        llm_request=detector.llm.request_spec() if detector.llm is not None else {},
        operational_events=previous_events + [{
            "event": "runner_start",
            "recorded_at": now_iso(),
            "resume": bool(resume),
        }],
    )
    if source_meta:
        manifest.fictional_notice = (
            "Zeroth-Korean 공개 음성은 CC BY 4.0 출처를 따르며, "
            "내부망 자료·실제 상담 녹취·실제 보험 고객 자료를 포함하지 않는다."
        )
        manifest.notes.append("data_source=" + json.dumps(source_meta, ensure_ascii=False, sort_keys=True))
    for note in cfg.get("notes", []) or []:
        manifest.notes.append(str(note))
    _save_manifest_pair(manifest, out_dir)

    def consume_detector_events(split: str, dialogue_id: str, condition: str, attempt: int) -> dict:
        """실행기에서 탐지기 telemetry와 fallback 오류를 한 번에 소비한다."""
        for failure in getattr(detector, "pop_failures", lambda: [])():
            manifest.failures.append({
                "split": split,
                "dialogue_id": dialogue_id,
                "condition": condition,
                "attempt": attempt,
                "error": failure.get("error", "탐지기 fallback"),
                "traceback": failure.get("traceback", ""),
            })
        events = list(getattr(detector, "pop_llm_stats", lambda: [])())
        if events:
            with llm_calls_path.open("a", encoding="utf-8") as f:
                for event in events:
                    f.write(json.dumps({
                        "recorded_at": now_iso(),
                        "split": split,
                        "dialogue_id": dialogue_id,
                        "condition": condition,
                        "attempt": attempt,
                        "response_preview": str(event.get("response_preview", ""))[:500],
                        "failure": bool(event.get("failure", False)),
                        "failure_reason": event.get("failure_reason"),
                        "empty_kind": event.get("empty_kind"),
                        "duration_s": event.get("duration_s"),
                        "request_sha256": event.get("request_sha256"),
                        "response_sha256": event.get("response_sha256"),
                        "request_options": event.get("request_options"),
                        "request_format": event.get("request_format"),
                        "request_think": event.get("request_think"),
                        "request_keep_alive": event.get("request_keep_alive"),
                        "timed_out": bool(event.get("timed_out", False)),
                        "retry": attempt > 0,
                        "retry_index": attempt,
                        "thinking_response": bool(event.get("thinking_response", False)),
                        "input_tokens": event.get("input_tokens"),
                        "prompt_eval_duration_s": event.get("prompt_eval_duration_s"),
                        "eval_tokens": event.get("eval_tokens"),
                        "eval_duration_s": event.get("eval_duration_s"),
                        "total_duration_s": event.get("total_duration_s"),
                        "located_candidates": event.get("located_candidates", 0),
                        "unlocated_candidates": event.get("unlocated_candidates", 0),
                    }, ensure_ascii=False) + "\n")
        return _summarize_llm_events(events)

    # 합성음
    audio_by_dialogue: dict[str, tuple[np.ndarray, int]] = {}
    dialogue_by_id: dict[str, Dialogue] = {}
    for split, ds in all_dialogues.items():
        for d in ds:
            if d.audio_path:
                source_audio, source_sr = read_wav(d.audio_path)
                if source_sr != sr:
                    raise ValueError(f"Zeroth 샘플레이트 불일치: {source_sr} != {sr}")
                d.duration = round(len(source_audio) / source_sr, 4)
                for turn in d.turns:
                    turn.start, turn.end = 0.0, d.duration
                audio_by_dialogue[d.dialogue_id] = (source_audio.astype(np.float32), source_sr)
            else:
                da = synthesize_dialogue(d, tts, sr=sr, turn_gap_s=turn_gap_s)
                audio_by_dialogue[d.dialogue_id] = (da.audio, da.sr)
            dialogue_by_id[d.dialogue_id] = d

    # 원시 기록·임베딩·전사문 수집. 모든 공유 상태는 조건 성공 후 progress가 커밋한다.
    records = progress.records
    transcripts = progress.transcripts
    embs = progress.embs
    embedding_rows = progress.embedding_rows
    max_retries = int(cfg.get("max_retries", 0))

    t_start = time.time()
    for split, ds in all_dialogues.items():
        for cond in conditions:
            transcripts.setdefault(split, {})[cond.id] = {}
            embs.setdefault(split, {})[cond.id] = []
        for d in ds:
            audio0, sr0 = audio_by_dialogue[d.dialogue_id]
            for cond in conditions:
                key = (split, d.dialogue_id, cond.id)
                existing = next((record for record in records if _record_key(record) == key), None)
                if resume and existing is not None and existing.error is None:
                    continue
                attempt = 0
                llm_stats = _empty_llm_stats()
                while True:
                    try:
                        t0 = time.time()
                        out = run_condition(d, audio0, sr0, cond, services)
                        llm_stats = _merge_llm_stats(
                            llm_stats,
                            consume_detector_events(split, d.dialogue_id, cond.id, attempt),
                        )
                        t1 = time.time()
                        ev = eval_asr_backend.transcribe(out.audio, sr0)
                        t2 = time.time()
                        rec = _evaluate(dialogue=d, cond=cond, out=out, eval_asr=ev, split=split, sr=sr0)
                        rec.timings_s = {"condition": round(t1 - t0, 4), "eval_asr": round(t2 - t1, 4)}
                        rec.retries = attempt
                        llm_stats["added_candidates"] = sum(
                            1 for span in (out.detection.spans if out.detection else [])
                            if span.method == "ollama_llm"
                        )
                        rec.llm_stats = llm_stats
                        extracted = extract_utterance_embeddings(out.audio, sr0, d, embedder)
                        progress.commit_success(rec, ev.text, extracted)
                        _persist_progress(out_dir, progress)
                        if verbose:
                            print(f"[{split}] {d.dialogue_id} {cond.id}: L1={(rec.n_leak_full + rec.n_leak_partial)}/{rec.n_gold} "
                                  f"R1={rec.r1_matched}/{rec.n_gold} O1={rec.o1:.3f} U1={rec.u1:.3f}", flush=True)
                        break
                    except Exception as e:
                        llm_stats = _merge_llm_stats(
                            llm_stats,
                            consume_detector_events(split, d.dialogue_id, cond.id, attempt),
                        )
                        manifest.failures.append({
                            "split": split, "dialogue_id": d.dialogue_id, "condition": cond.id,
                            "attempt": attempt, "error": f"{type(e).__name__}: {e}",
                            "traceback": traceback.format_exc()[-1500:],
                        })
                        if attempt < max_retries:
                            attempt += 1
                            continue
                        rec = RunRecord(
                            dialogue_id=d.dialogue_id, condition=cond.id, template_id=d.template_id,
                            consultation_type=d.consultation_type, split=split,
                            speakers=[s.speaker_id for s in d.speakers], n_gold=len(d.gold),
                            duration=d.duration, error=f"{type(e).__name__}: {e}", retries=attempt,
                            llm_stats=llm_stats,
                        )
                        progress.commit_failure(rec)
                        _persist_progress(out_dir, progress)
                        break

    # ---- U2 상담 유형 분류 (조건별: train 전사문으로 학습 → test 예측) ----
    test_recs = [r for r in records if r.split == "test"]
    for cond in conditions:
        train_docs, train_labels = [], []
        for d in dialogues_train:
            train_docs.append(transcripts.get("train", {}).get(cond.id, {}).get(d.dialogue_id, ""))
            train_labels.append(d.consultation_type)
        test_docs, test_recs_c = [], []
        for r in test_recs:
            if r.condition == cond.id:
                test_docs.append(transcripts.get("test", {}).get(cond.id, {}).get(r.dialogue_id, ""))
                test_recs_c.append(r)
        if len(set(train_labels)) >= 2 and all(t.strip() for t in train_docs):
            clf = TfidfCentroidClassifier().fit(train_docs, train_labels)
            preds = clf.predict(test_docs)
        else:
            clf = KeywordClassifier()
            preds = clf.predict(test_docs)
        for r, p in zip(test_recs_c, preds):
            r.u2_pred = p
            r.u2_true = r.consultation_type

    # ---- S1 화자 동일오류율 ----
    scoring = cfg.get("scoring", {})
    n_boot = int(scoring.get("bootstrap_n", 1000))
    eer_boot = int(scoring.get("eer_bootstrap_n", 400))
    attack_modes: list[str] = list(scoring.get("s1_attack_modes", ["ignorant", "lazy_informed", "semi_informed"]))
    max_diff_pairs = int(scoring.get("s1_max_diff_pairs", 3000))
    ci_level = float(scoring.get("ci", 0.95))
    s1_results: dict[str, dict[str, dict]] = {c: {} for c in cond_ids}
    trials_by_mode: dict[str, dict[str, object]] = {m: {} for m in attack_modes}

    test_embs_A = embs.get("test", {}).get("A", [])
    for cond in conditions:
        test_e = embs.get("test", {}).get(cond.id, [])
        train_e = embs.get("train", {}).get(cond.id, [])
        if not test_e:
            continue
        for mode in attack_modes:
            tri = None
            if mode == "ignorant":
                if not test_embs_A:
                    continue
                tri = build_trials(test_e, test_embs_A, max_diff_pairs=max_diff_pairs, seed=seed)
            elif mode == "lazy_informed":
                tri = build_trials(test_e, test_e, max_diff_pairs=max_diff_pairs, seed=seed)
            elif mode == "semi_informed":
                # 프로토타입 semi-informed: 같은 변환 도구로 만든 익명화 학습 발화(train split)에 선형 판별 투영을 적합
                if len(train_e) < 8:
                    continue
                X = np.vstack([v for _u, _s, v in train_e])
                labels = [s for _u, s, _v in train_e]
                if len(set(labels)) < 2:
                    continue
                W = fit_lda_projection(X, labels, max_dim=int(scoring.get("semi_max_dim", 32)))
                proj_test = [(u, s, apply_projection(v.reshape(1, -1), W)[0]) for u, s, v in test_e]
                tri = build_trials(proj_test, proj_test, max_diff_pairs=max_diff_pairs, seed=seed)
            elif mode in ("semi_informed_plda", "semi_informed_adapted"):
                if len(train_e) < 8:
                    continue
                X = np.vstack([v for _u, _s, v in train_e])
                labels = [s for _u, s, _v in train_e]
                if len(set(labels)) < 2:
                    continue
                plda = fit_plda_backend(
                    X, labels, max_dim=int(scoring.get("semi_max_dim", 32)),
                )
                tri = build_plda_trials(test_e, test_e, plda, max_diff_pairs=max_diff_pairs, seed=seed)
            if tri is None or tri.scores.size == 0:
                continue
            eer, lo, hi = bootstrap_eer_ci(tri, n_boot=eer_boot, conf=ci_level, seed=seed + 17)
            s1_results[cond.id][mode] = {
                "eer": eer, "ci_low": lo, "ci_high": hi,
                "n_same": int((tri.labels == 1).sum()), "n_diff": int((tri.labels == 0).sum()),
            }
            trials_by_mode[mode][cond.id] = tri

    # ---- 주 비교 (Holm 보정: L1 D1 vs B, S1 D1 vs C) ----
    comparisons: list[dict] = []
    if "D1" in cond_ids and "B" in cond_ids:
        a_vals, b_vals, clusters = [], [], []
        for r_d1 in [r for r in test_recs if r.condition == "D1"]:
            r_b = next((r for r in test_recs if r.condition == "B" and r.dialogue_id == r_d1.dialogue_id), None)
            if r_b is None:
                continue
            d = dialogue_by_id[r_d1.dialogue_id]
            spk_of_item = {g.item_id: g.speaker_id for g in d.gold}
            le_d1 = {l["item_id"]: (1.0 if l["leak_type"] != "none" else 0.0) for l in r_d1.leaks}
            le_b = {l["item_id"]: (1.0 if l["leak_type"] != "none" else 0.0) for l in r_b.leaks}
            for g in d.gold:
                a_vals.append(le_d1.get(g.item_id, 0.0))
                b_vals.append(le_b.get(g.item_id, 0.0))
                clusters.append(spk_of_item[g.item_id])
        if a_vals:
            diff, lo, hi, p = paired_cluster_bootstrap_diff(a_vals, b_vals, clusters, n_boot=n_boot, conf=ci_level, seed=seed + 31)
            comparisons.append({
                "id": "L1_D1_vs_B", "metric": "L1", "a": "D1", "b": "B",
                "estimate_a": float(np.mean(a_vals)), "estimate_b": float(np.mean(b_vals)),
                "diff": diff, "ci_low": lo, "ci_high": hi, "p_raw": p,
                "note": "주 비교 1 (짝지은 항목, 화자 단위 부트스트랩)",
            })
    s1_mode_for_primary = "semi_informed" if "semi_informed" in attack_modes else ("lazy_informed" if "lazy_informed" in attack_modes else None)
    if s1_mode_for_primary and "D1" in trials_by_mode[s1_mode_for_primary] and "C" in trials_by_mode[s1_mode_for_primary]:
        ta = trials_by_mode[s1_mode_for_primary]["D1"]
        tb = trials_by_mode[s1_mode_for_primary]["C"]
        diff, lo, hi, p = paired_bootstrap_eer_diff(ta, tb, n_boot=eer_boot, conf=ci_level, seed=seed + 47)
        comparisons.append({
            "id": "S1_D1_vs_C", "metric": "S1(EER, " + s1_mode_for_primary + ")", "a": "D1", "b": "C",
            "estimate_a": ta.eer(), "estimate_b": tb.eer(),
            "diff": diff, "ci_low": lo, "ci_high": hi, "p_raw": p,
            "note": "주 비교 2 (화자 재표집, EER 차이)",
        })
    # 탐색적 비교: D1 vs D2 (순서 효과), L1·S1
    if "D1" in cond_ids and "D2" in cond_ids:
        a_vals, b_vals, clusters = [], [], []
        for r_d1 in [r for r in test_recs if r.condition == "D1"]:
            r_d2 = next((r for r in test_recs if r.condition == "D2" and r.dialogue_id == r_d1.dialogue_id), None)
            if r_d2 is None:
                continue
            d = dialogue_by_id[r_d1.dialogue_id]
            le1 = {l["item_id"]: (1.0 if l["leak_type"] != "none" else 0.0) for l in r_d1.leaks}
            le2 = {l["item_id"]: (1.0 if l["leak_type"] != "none" else 0.0) for l in r_d2.leaks}
            for g in d.gold:
                a_vals.append(le1.get(g.item_id, 0.0))
                b_vals.append(le2.get(g.item_id, 0.0))
                clusters.append(g.speaker_id)
        if a_vals:
            diff, lo, hi, p = paired_cluster_bootstrap_diff(a_vals, b_vals, clusters, n_boot=n_boot, conf=ci_level, seed=seed + 53)
            comparisons.append({
                "id": "L1_D1_vs_D2", "metric": "L1", "a": "D1", "b": "D2",
                "estimate_a": float(np.mean(a_vals)), "estimate_b": float(np.mean(b_vals)),
                "diff": diff, "ci_low": lo, "ci_high": hi, "p_raw": p, "note": "탐색적: 처리 순서 효과",
            })
        if s1_mode_for_primary and "D1" in trials_by_mode[s1_mode_for_primary] and "D2" in trials_by_mode[s1_mode_for_primary]:
            ta = trials_by_mode[s1_mode_for_primary]["D1"]; tb = trials_by_mode[s1_mode_for_primary]["D2"]
            diff, lo, hi, p = paired_bootstrap_eer_diff(ta, tb, n_boot=eer_boot, conf=ci_level, seed=seed + 59)
            comparisons.append({
                "id": "S1_D1_vs_D2", "metric": "S1(EER, " + s1_mode_for_primary + ")", "a": "D1", "b": "D2",
                "estimate_a": ta.eer(), "estimate_b": tb.eer(),
                "diff": diff, "ci_low": lo, "ci_high": hi, "p_raw": p, "note": "탐색적: 처리 순서 효과",
            })

    primary = [c for c in comparisons if c["id"] in ("L1_D1_vs_B", "S1_D1_vs_C")]
    adj = holm_adjust([c["p_raw"] for c in primary])
    for c, pa in zip(primary, adj):
        c["p_holm"] = pa
    for c in comparisons:
        c.setdefault("p_holm", None)

    # ---- 집계 ----
    summary = _summarize(test_recs, cond_ids, dialogues_test, s1_results, attack_modes, ci_level=ci_level)
    subgroup = _subgroup_analysis(test_recs, cond_ids, dialogue_by_id)

    # ---- 저장 ----
    manifest.llm_stats = _aggregate_llm_stats(records)
    _write_metrics_csv(out_dir / "metrics.csv", summary, cond_ids)
    _write_comparisons_csv(out_dir / "comparisons.csv", comparisons)
    _persist_progress(out_dir, progress)
    manifest.models = enrich_model_infos(manifest.models, root, cfg)
    manifest.notes.append(f"elapsed_s={round(time.time() - t_start, 2)}")
    (out_dir / "report.md").write_text(
        render_report(manifest, cfg, cond_ids, summary, comparisons, subgroup, s1_results, attack_modes,
                      len(dialogues_train), len(dialogues_test)),
        encoding="utf-8",
    )
    artifact_names = (
        "raw.jsonl", "metrics.csv", "comparisons.csv",
        "config_resolved.json", "report.md", "embeddings.jsonl", "llm_calls.jsonl",
    )
    manifest.artifacts = {
        name: {
            "sha256": sha256_file(out_dir / name),
            "bytes": (out_dir / name).stat().st_size,
        }
        for name in artifact_names
    }
    manifest.run_status = "completed"
    _save_manifest_pair(manifest, out_dir)
    return out_dir


# ---------------------------------------------------------------------------
# 대화×조건 기록
# ---------------------------------------------------------------------------
def _evaluate(dialogue: Dialogue, cond, out, eval_asr, split: str, sr: int = 16000) -> RunRecord:
    duration = len(out.audio) / sr if out.audio is not None else dialogue.duration
    leaks = []
    n_full = n_partial = 0
    causes: dict[str, int] = {}
    has_redaction = out.redaction is not None and cond.redact
    for g in dialogue.gold:
        lj = judge_leak(g, eval_asr)
        if lj.leak_type != "none":
            if lj.leak_type == "full":
                n_full += 1
            else:
                n_partial += 1
            if has_redaction:
                lj.cause = classify_leak_cause(
                    g, lj, out.detection, out.redaction, out.pipeline_asr, oracle=cond.oracle
                )
                causes[lj.cause] = causes.get(lj.cause, 0) + 1
        leak = to_jsonable(lj)
        # 독립 재계산기가 화자 단위 부트스트랩을 재현할 수 있도록 저장한다.
        leak["speaker_id"] = g.speaker_id
        leaks.append(leak)
    r1_matched = sum(1 for g in dialogue.gold if detection_matches_gold(out.detection, g)) if out.detection else 0
    o1, over_s, ns_s = compute_o1(dialogue.gold, out.redaction, duration)
    errors, ref_len, u1 = compute_u1(dialogue, eval_asr, out.redaction)
    return RunRecord(
        dialogue_id=dialogue.dialogue_id,
        condition=cond.id,
        template_id=dialogue.template_id,
        consultation_type=dialogue.consultation_type,
        split=split,
        speakers=[s.speaker_id for s in dialogue.speakers],
        n_gold=len(dialogue.gold),
        n_leak_full=n_full,
        n_leak_partial=n_partial,
        r1_matched=r1_matched,
        detections=len(out.detection.spans) if out.detection else 0,
        e1_causes=causes,
        over_redaction_s=round(over_s, 4),
        non_target_s=round(ns_s, 4),
        o1=round(o1, 5),
        cer_errors=int(errors),
        cer_ref_len=int(ref_len),
        u1=round(float(u1), 5),
        duration=round(duration, 3),
        leaks=leaks,
        intervals=[to_jsonable(iv) for iv in (out.redaction.intervals if out.redaction else [])],
        detection_spans=[to_jsonable(s) for s in (out.detection.spans if out.detection else [])],
        gold_spans=[
            {
                "item_id": g.item_id,
                "category": g.category.value,
                "subtype": g.subtype,
                "char_start": g.char_start,
                "char_end": g.char_end,
                "time_start": g.time_start,
                "time_end": g.time_end,
            }
            for g in dialogue.gold
        ],
        pipeline_asr_text=out.pipeline_asr.text if out.pipeline_asr else None,
        eval_asr_text=eval_asr.text,
    )


# ---------------------------------------------------------------------------
# 집계
# ---------------------------------------------------------------------------
def _summarize(records, cond_ids, dialogues_test, s1_results, attack_modes, ci_level=0.95):
    seed = 0
    summary: dict[str, dict] = {}
    d_by_id = {d.dialogue_id: d for d in dialogues_test}
    for cid in cond_ids:
        rs = [r for r in records if r.condition == cid and r.error is None]
        if not rs:
            summary[cid] = {"n_dialogues": 0}
            continue
        # 항목별 누출 여부 + 화자(클러스터)
        vals, clusters = [], []
        full = partial = gold_total = 0
        for r in rs:
            d = d_by_id.get(r.dialogue_id)
            spk_of = {g.item_id: g.speaker_id for g in d.gold} if d else {}
            for l in r.leaks:
                leaked = 0.0 if l["leak_type"] == "none" else 1.0
                vals.append(leaked)
                clusters.append(spk_of.get(l["item_id"], r.dialogue_id))
                gold_total += 1
                if l["leak_type"] == "full":
                    full += 1
                elif l["leak_type"] == "partial":
                    partial += 1
        mean, lo, hi, _ = cluster_bootstrap_mean_ci(vals, clusters, n_boot=1000, conf=ci_level, seed=seed + 7)
        r1_num = sum(r.r1_matched for r in rs)
        o1 = sum(r.over_redaction_s for r in rs) / max(1e-9, sum(r.non_target_s for r in rs))
        u1 = sum(r.cer_errors for r in rs) / max(1, sum(r.cer_ref_len for r in rs))
        causes: dict[str, int] = {}
        n_leaks = 0
        for r in rs:
            for k, v in r.e1_causes.items():
                causes[k] = causes.get(k, 0) + v
                n_leaks += v
        u2_ok = sum(1 for r in rs if r.u2_pred is not None and r.u2_pred == r.u2_true)
        u2_n = sum(1 for r in rs if r.u2_pred is not None)
        s1 = s1_results.get(cid, {})
        row = {
            "condition": cid,
            "n_dialogues": len(rs),
            "n_gold": gold_total,
            "l1": mean, "l1_ci_low": lo, "l1_ci_high": hi,
            "l1_full": full / gold_total if gold_total else float("nan"),
            "l1_partial": partial / gold_total if gold_total else float("nan"),
            "l1_n_full": full, "l1_n_partial": partial,
            "r1": r1_num / gold_total if gold_total else float("nan"),
            "o1": o1, "u1": u1,
            "u2_acc": (u2_ok / u2_n) if u2_n else float("nan"),
            "u2_n": u2_n,
            "e1_total": n_leaks,
            "e1_causes": causes,
            "e1_asr_error": causes.get("asr_error", 0) / n_leaks if n_leaks else float("nan"),
            "e1_detection_miss": causes.get("detection_miss", 0) / n_leaks if n_leaks else float("nan"),
            "e1_time_alignment_error": causes.get("time_alignment_error", 0) / n_leaks if n_leaks else float("nan"),
            "e1_other": causes.get("other", 0) / n_leaks if n_leaks else float("nan"),
            "s1": s1,
        }
        for mode in ("ignorant", "lazy_informed", "semi_informed", "semi_informed_plda", "semi_informed_adapted"):
            m = s1.get(mode)
            row[f"s1_{mode}_eer"] = m["eer"] if m else float("nan")
            row[f"s1_{mode}_ci_low"] = m["ci_low"] if m else float("nan")
            row[f"s1_{mode}_ci_high"] = m["ci_high"] if m else float("nan")
        strong = None
        for mode in ("semi_informed", "lazy_informed", "ignorant"):
            if mode in s1:
                strong = mode
                break
        row["s1_strongest_mode"] = strong
        row["s1_strongest_eer"] = s1[strong]["eer"] if strong else float("nan")
        summary[cid] = row
    return summary


def _subgroup_analysis(records, cond_ids, dialogue_by_id):
    """탐색적 하위 분석: 정보 종류·화자 성별·연령대별 L1 (조건별)."""
    out: dict[str, dict] = {}
    for cid in cond_ids:
        rs = [r for r in records if r.condition == cid and r.error is None]
        by_cat: dict[str, list[float]] = {}
        by_gender: dict[str, list[float]] = {}
        by_age: dict[str, list[float]] = {}
        for r in rs:
            d = dialogue_by_id.get(r.dialogue_id)
            meta = {g.item_id: g for g in d.gold} if d else {}
            spk_meta = {s.speaker_id: s for s in d.speakers} if d else {}
            for l in r.leaks:
                g = meta.get(l["item_id"])
                v = 0.0 if l["leak_type"] == "none" else 1.0
                by_cat.setdefault(l["category"], []).append(v)
                if g is not None:
                    sp = spk_meta.get(g.speaker_id)
                    if sp is not None:
                        by_gender.setdefault(sp.gender, []).append(v)
                        by_age.setdefault(sp.age_group, []).append(v)
        out[cid] = {
            "by_category": {k: {"l1": float(np.mean(v)), "n": len(v)} for k, v in sorted(by_cat.items())},
            "by_gender": {k: {"l1": float(np.mean(v)), "n": len(v)} for k, v in sorted(by_gender.items())},
            "by_age_group": {k: {"l1": float(np.mean(v)), "n": len(v)} for k, v in sorted(by_age.items())},
        }
    return out


# ---------------------------------------------------------------------------
# CSV·보고서
# ---------------------------------------------------------------------------
_METRIC_COLS = [
    "condition", "n_dialogues", "n_gold", "l1", "l1_ci_low", "l1_ci_high", "l1_full", "l1_partial",
    "l1_n_full", "l1_n_partial", "r1", "o1", "u1", "u2_acc", "u2_n", "e1_total",
    "e1_asr_error", "e1_detection_miss", "e1_time_alignment_error", "e1_other",
    "s1_ignorant_eer", "s1_ignorant_ci_low", "s1_ignorant_ci_high",
    "s1_lazy_informed_eer", "s1_lazy_informed_ci_low", "s1_lazy_informed_ci_high",
    "s1_semi_informed_eer", "s1_semi_informed_ci_low", "s1_semi_informed_ci_high",
    "s1_strongest_mode", "s1_strongest_eer",
]


def _write_metrics_csv(path: Path, summary: dict, cond_ids: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(_METRIC_COLS)
        for cid in cond_ids:
            row = summary.get(cid, {})
            w.writerow([_fmt_csv(row.get(k)) for k in _METRIC_COLS])


def _fmt_csv(v):
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return f"{v:.4f}"
    return v if v is not None else ""


def _write_comparisons_csv(path: Path, comparisons: list[dict]) -> None:
    cols = ["id", "metric", "a", "b", "estimate_a", "estimate_b", "diff", "ci_low", "ci_high", "p_raw", "p_holm", "note"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for c in comparisons:
            w.writerow([_fmt_csv(c.get(k)) if isinstance(c.get(k), float) else c.get(k) for k in cols])


def _pct(x: float | None) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{100 * x:.1f}%"


def _f(x, nd=3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}"


def render_report(manifest: RunManifest, cfg: dict, cond_ids: list[str], summary: dict, comparisons: list[dict],
                  subgroup: dict, s1_results: dict, attack_modes: list[str], n_train: int, n_test: int) -> str:
    L: list[str] = []
    L.append(f"# 음성 비식별 로컬 프로토타입 실행 보고서 — `{manifest.run_id}`\n")
    L.append("> **데이터 고지**: 모든 대본·음성·개인정보 값은 **100% 허구(합성)** 이며 실제 상담 음성·실제 개인정보를 포함하지 않는다.\n")
    L.append("## 1. 실행 정보\n")
    L.append(f"- 생성 시각: {manifest.created_at}")
    L.append(f"- 프로젝트: `{cfg.get('project', 'voice-deid-pilot')}` / 패키지 `voicedeid`")
    L.append(f"- 설정 파일: `{manifest.config_path}`")
    L.append(f"- **protocol_hash**: `{manifest.protocol_hash}`")
    L.append(f"- **code_hash**: `{manifest.code_hash}`")
    L.append(f"- git commit: `{manifest.git.get('commit')}` (branch `{manifest.git.get('branch')}`, dirty={manifest.git.get('dirty')})")
    L.append(f"- seed: `{manifest.seed}` · 대화 수: train {n_train} / test {n_test}")
    backends = {k: (v or {}).get("id") if isinstance(v, dict) else v for k, v in manifest.models.items()}
    L.append("- 백엔드: " + ", ".join(f"{k}=`{v}`" for k, v in backends.items()))
    L.append(f"- 조건: {', '.join(cond_ids)}")
    L.append("")
    if any((manifest.models.get(k) or {}).get("backend") == "mock" for k in ("tts", "asr_pipeline")):
        L.append("> ⚠️ **mock 백엔드 실행**: 합성 톤 코덱(글자별 25ms 톤)과 오류 모의로 파이프라인 기능을 검증한 결과다. "
                 "수치는 실제 음성·실제 모델의 성능이 **아니다**. 실제 모델 파일럿은 `configs/pilot_local_pc.yaml` 로 실행한다.\n")

    L.append("## 2. 조건별 지표 (test split, 짝지은 비교)\n")
    L.append("| 조건 | 대화 | 정답항목 | **L1 잔존 누출** (95% CI) | 전면/부분 | R1 탐지 재현율 | O1 과잉 제거 | U1 CER | U2 정확도 | **S1 EER** (최강 공격자) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for cid in cond_ids:
        r = summary.get(cid, {})
        if not r or r.get("n_dialogues", 0) == 0:
            L.append(f"| {cid} | 0 | — | — | — | — | — | — | — | — |")
            continue
        s1s = _pct(r.get("s1_strongest_eer")) + (f" ({r['s1_strongest_mode']})" if r.get("s1_strongest_mode") else "")
        L.append(
            f"| {cid} | {r['n_dialogues']} | {r['n_gold']} | {_pct(r['l1'])} ({_pct(r['l1_ci_low'])}–{_pct(r['l1_ci_high'])}) "
            f"| {_pct(r['l1_full'])} / {_pct(r['l1_partial'])} | {_pct(r['r1'])} | {_pct(r['o1'])} | {_pct(r['u1'])} "
            f"| {_pct(r['u2_acc'])} | {s1s} |"
        )
    L.append("")
    L.append("정의: L1=(전면+부분 누출 항목)/정답 항목, 부분 누출=번호·금액류(주민등록번호·전화·카드·계좌·보험료·보험금 등 금액) 일부 자리만 복원, R1=탐지 스팬이 정답 구간 50% 이상 덮은 항목 비율, "
             "O1=잘못 제거된 비대상 시간/전체 비대상 시간, U1=비대상 정답 글자 대비 편집거리, U2=상담유형 분류 정확도(test), S1=EER(50%에 가까울수록 안전).\n")

    L.append("### E1 누출 원인 분해 (제거를 수행한 조건)\n")
    L.append("| 조건 | 누출 수 | ASR 오류 | 탐지 누락 | 시간 정렬 오차 | 기타 |")
    L.append("|---|---|---|---|---|---|")
    for cid in cond_ids:
        r = summary.get(cid, {})
        if not r or r.get("e1_total", 0) == 0:
            continue
        L.append(f"| {cid} | {r['e1_total']} | {_pct(r['e1_asr_error'])} ({r['e1_causes'].get('asr_error', 0)}) | "
                 f"{_pct(r['e1_detection_miss'])} ({r['e1_causes'].get('detection_miss', 0)}) | "
                 f"{_pct(r['e1_time_alignment_error'])} ({r['e1_causes'].get('time_alignment_error', 0)}) | "
                 f"{_pct(r['e1_other'])} ({r['e1_causes'].get('other', 0)}) |")
    L.append("")
    L.append("분류 규칙: ① 탐지 스팬이 정답을 못 덮음 → 파이프라인 ASR 이 못 받아썼으면 `asr_error`, 받아썼는데 탐지 실패면 `detection_miss` "
             "② 탐지했는데도 누출 → `time_alignment_error`(여유·경계 부족) ③ 정답 구간 98% 이상 제거 후 누출 → `other`.\n")

    L.append("## 3. 주 비교 (Holm 보정)\n")
    L.append("| 비교 | 지표 | a | b | a 값 | b 값 | 차이 (a−b) | 95% CI | p (raw) | p (Holm) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for c in comparisons:
        L.append(f"| {c['id']} | {c['metric']} | {c['a']} | {c['b']} | {_f(c['estimate_a'])} | {_f(c['estimate_b'])} | "
                 f"{_f(c['diff'])} | {_f(c['ci_low'])} – {_f(c['ci_high'])} | {_f(c['p_raw'])} | {_f(c['p_holm']) if c['p_holm'] is not None else '—'} |")
    L.append("")
    L.append("- 주 비교 2개(L1: D1 vs B, S1: D1 vs C)에만 Holm 보정을 적용하고, 나머지(D1 vs D2 등)는 탐색적 결과다.")
    L.append("- L1 차이는 음수(a가 더 낮음=더 안전), S1 차이는 양수(D1의 EER이 더 높음=더 안전)를 뜻한다.")
    L.append("- p 값은 화자 단위 부트스트랩 분포에서 얻은 양측 근사값이다(프로토타입 수준).\n")

    L.append("## 4. 화자 재식별 S1 — 공격자 수준별 EER\n")
    L.append("| 조건 | " + " | ".join(f"{m}" for m in attack_modes) + " |")
    L.append("|---" * (1 + len(attack_modes)) + "|")
    for cid in cond_ids:
        s1 = s1_results.get(cid, {})
        cells = []
        for m in attack_modes:
            v = s1.get(m)
            cells.append(f"{_pct(v['eer'])} ({_pct(v['ci_low'])}–{_pct(v['ci_high'])})" if v else "—")
        L.append(f"| {cid} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("- ignorant: 처리된 등록 음성 vs **원본** 시험 음성. lazy-informed: 처리된 등록 vs 처리된 시험. "
             "semi-informed(프로토타입): 같은 변환으로 만든 train split 익명화 음성에 LDA 선형 투영을 적합한 공격자"
             "(VPC 2026 의 ECAPA+WavLM 융합 파인튜닝 공격자가 아닌 축소판). 결론은 가장 강한 공격자(semi_informed 우선)로 본다.\n")

    L.append("## 5. 탐색적 하위 분석 (test split) — 정보 종류별 L1\n")
    L.append("4분류: 개인정보(개인정보 보호법 제2조) · 고유식별정보(시행령 제19조) · 개인신용정보(신용정보법 제2조 제1호의3다목, 보험료·보험금 포함) · 병력정보(개인정보 보호법 제23조·신용정보법 제33조 제2항) — 설계서의 4분류를 법령 용어에 맞춰 정정.\n")
    cats = [c.value for c in Category]
    L.append("| 조건 | " + " | ".join(CATEGORY_KO[Category(c)] for c in cats) + " |")
    L.append("|---" * (1 + len(cats)) + "|")
    for cid in cond_ids:
        sg = subgroup.get(cid, {}).get("by_category", {})
        if not sg:
            continue
        L.append(f"| {cid} | " + " | ".join(f"{_pct(sg.get(c, {}).get('l1'))} (n={sg.get(c, {}).get('n', 0)})" for c in cats) + " |")
    L.append("")
    L.append("| 조건 | 남 | 여 | " + " | ".join(sorted({a for cid in cond_ids for a in subgroup.get(cid, {}).get('by_age_group', {})})) + " |")
    L.append("|---|---|---" + "|---" * len(sorted({a for cid in cond_ids for a in subgroup.get(cid, {}).get('by_age_group', {})})) + "|")
    ages = sorted({a for cid in cond_ids for a in subgroup.get(cid, {}).get("by_age_group", {})})
    for cid in cond_ids:
        sg = subgroup.get(cid, {})
        g = sg.get("by_gender", {})
        a = sg.get("by_age_group", {})
        if not g and not a:
            continue
        L.append(f"| {cid} | {_pct(g.get('M', {}).get('l1'))} | {_pct(g.get('F', {}).get('l1'))} | " + " | ".join(_pct(a.get(x, {}).get("l1")) for x in ages) + " |")
    L.append("")
    L.append("하위 분석은 표본이 작아 **탐색 결과**로만 표시한다.\n")

    L.append("## 6. 실패·재시도 기록\n")
    if not manifest.failures:
        L.append("- 실패 없음.")
    else:
        for fl in manifest.failures[:50]:
            L.append(f"- [{fl['split']}] {fl['dialogue_id']} {fl['condition']} (attempt {fl['attempt']}): {fl['error']}")
    L.append("")
    L.append("## 7. 주의 사항\n")
    L.append("- 이 처리는 익명화를 보장하지 않는다 → 논문에는 '재식별 위험 감소'로 쓴다.")
    L.append("- mock 실행 수치는 파이프라인 기능 검증용이며, 실제 모델·실제 음성 성능은 파일럿에서 확인해야 한다.")
    L.append("- 모델 라이선스·법령 근거는 `docs/프로토타입_노트.md` 및 사전조사 보고서 참조.")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="음성 비식별 로컬 프로토타입 실행")
    ap.add_argument("--config", required=True, help="YAML 설정 경로 (예: configs/smoke.yaml)")
    ap.add_argument("--out", default=None, help="출력 상위 디렉터리 (기본: 설정의 runs_dir)")
    ap.add_argument("--run-id", default=None, help="실행 id (기본: run_name_타임스탬프)")
    ap.add_argument(
        "--limit", type=int, default=None,
        help="test/train 대화 수 상한 (Zeroth는 split별 화자 수, 빠른 점검용)",
    )
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--resume", action="store_true", help="기존 run의 성공 조건을 건너뛰고 이어서 실행")
    ap.add_argument("--vc-alpha", type=float, default=None, help="McAdams alpha 설정 override")
    args = ap.parse_args(argv)
    out = run_experiment(args.config, out_override=args.out, run_id=args.run_id,
                         limit_dialogues=args.limit, verbose=not args.quiet, resume=args.resume,
                         vc_alpha=args.vc_alpha)
    print(f"완료: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
