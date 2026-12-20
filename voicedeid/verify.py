"""실험 산출물과 프로토콜 동결을 읽기 전용으로 검증한다.

사용법::

    python -m voicedeid.verify --run-dir runs/<run_id>
    python -m voicedeid.verify --run-dir runs/<run_id> --strict-code
    python -m voicedeid.verify --freeze --config configs/final.yaml --tag protocol-v1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .manifest import code_hash, protocol_hash, sha256_file


_METRIC_COLS = [
    "condition", "n_dialogues", "n_gold", "l1", "l1_ci_low", "l1_ci_high", "l1_full", "l1_partial",
    "l1_n_full", "l1_n_partial", "r1", "o1", "u1", "u2_acc", "u2_n", "e1_total",
    "e1_asr_error", "e1_detection_miss", "e1_time_alignment_error", "e1_other",
    "s1_ignorant_eer", "s1_ignorant_ci_low", "s1_ignorant_ci_high",
    "s1_lazy_informed_eer", "s1_lazy_informed_ci_low", "s1_lazy_informed_ci_high",
    "s1_semi_informed_eer", "s1_semi_informed_ci_low", "s1_semi_informed_ci_high",
    "s1_strongest_mode", "s1_strongest_eer",
]
_LEGACY_METRIC_COLS = _METRIC_COLS
_COMPARISON_COLS = [
    "id", "metric", "a", "b", "estimate_a", "estimate_b", "diff",
    "ci_low", "ci_high", "p_raw", "p_holm", "note",
]
_CATEGORIES = {"personal_info", "unique_id", "credit_info", "medical"}
_LEAK_TYPES = {"none", "full", "partial"}
_CAUSES = {None, "asr_error", "detection_miss", "time_alignment_error", "other"}


def _sha256(path: Path) -> str:
    return sha256_file(path)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _check(condition: bool, errors: list[str], message: str) -> None:
    if not condition:
        errors.append(message)


def _parse_number(value: str) -> bool:
    if value == "":
        return True
    try:
        value_f = float(value)
        return math.isfinite(value_f) or math.isnan(value_f)
    except (TypeError, ValueError):
        return False


def _expected_dialogue_counts(manifest: dict) -> tuple[int, int]:
    """실행 manifest의 실제 대화 수를 반환한다.

    새 run은 ``actual_data``에 limit 적용 후의 n_train/n_test를 저장한다.
    이전 manifest에는 이 필드가 없으므로 기존 설정값으로 하위 호환한다.
    """
    data = (manifest.get("config") or {}).get("data") or {}
    configured_train = int(data.get("n_train", 0))
    configured_test = int(data.get("n_test", 0))
    actual = manifest.get("actual_data")
    if not isinstance(actual, dict):
        return configured_train, configured_test
    limit = actual.get("limit")
    if actual.get("n_train") is None:
        n_train = min(configured_train, int(limit)) if limit is not None else configured_train
    else:
        n_train = int(actual["n_train"])
    if actual.get("n_test") is None:
        n_test = min(configured_test, int(limit)) if limit is not None else configured_test
    else:
        n_test = int(actual["n_test"])
    return n_train, n_test


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _validate_raw(
    run_dir: Path,
    manifest: dict,
    errors: list[str],
    warnings: list[str] | None = None,
) -> tuple[list[dict], dict[str, dict]]:
    raw_path = run_dir / "raw.jsonl"
    records: list[dict] = []
    by_key: dict[str, dict] = {}
    cfg = manifest.get("config") or {}
    conds = set(cfg.get("conditions") or [])
    configured_train, configured_test = _expected_dialogue_counts(manifest)
    try:
        lines = raw_path.read_text(encoding="utf-8").splitlines()
    except Exception as e:
        errors.append(f"raw.jsonl 읽기 실패: {e}")
        return records, by_key
    for i, line in enumerate(lines, 1):
        try:
            rec = json.loads(line)
        except Exception as e:
            errors.append(f"raw.jsonl {i}행 JSON 파싱 실패: {e}")
            continue
        records.append(rec)
        required = {"dialogue_id", "condition", "split", "n_gold", "leaks", "e1_causes", "error", "retries"}
        missing = required - set(rec)
        _check(not missing, errors, f"raw.jsonl {i}행 필수 키 누락: {sorted(missing)}")
        cond = rec.get("condition")
        split = rec.get("split")
        _check(cond in conds, errors, f"raw.jsonl {i}행 잘못된 condition: {cond!r}")
        _check(split in {"train", "test"}, errors, f"raw.jsonl {i}행 잘못된 split: {split!r}")
        key = f"{rec.get('dialogue_id')}::{cond}"
        _check(key not in by_key, errors, f"raw.jsonl 중복 dialogue_id·condition: {key}")
        by_key[key] = rec
        for leak in rec.get("leaks") or []:
            _check(leak.get("category") in _CATEGORIES, errors,
                   f"raw.jsonl {i}행 잘못된 leak category: {leak.get('category')!r}")
            _check(leak.get("leak_type") in _LEAK_TYPES, errors,
                   f"raw.jsonl {i}행 잘못된 leak_type: {leak.get('leak_type')!r}")
            _check(leak.get("cause") in _CAUSES, errors,
                   f"raw.jsonl {i}행 잘못된 leak cause: {leak.get('cause')!r}")

    n_train, n_test = configured_train, configured_test
    data_cfg = (manifest.get("config") or {}).get("data") or {}
    if data_cfg.get("source") == "zeroth_korean":
        inferred = (
            len({r.get("dialogue_id") for r in records if r.get("split") == "train"}),
            len({r.get("dialogue_id") for r in records if r.get("split") == "test"}),
        )
        if inferred != (configured_train, configured_test) and any(inferred):
            n_train, n_test = inferred
            if warnings is not None:
                warnings.append(
                    "Zeroth actual_data가 raw.jsonl와 불일치하여 raw 기준으로 판정: "
                    f"manifest=({configured_train}, {configured_test}), "
                    f"raw=({n_train}, {n_test})"
                )
    nmax = (n_train + n_test) * max(1, len(conds))
    _check(len(lines) <= nmax, errors, f"raw.jsonl 행 수 초과: {len(lines)} > {nmax}")
    expected = (n_train + n_test) * len(conds)
    if expected:
        _check(len(records) == expected, errors, f"raw.jsonl 행 수 불일치: {len(records)} != {expected}")
    return records, by_key


def _validate_metrics(run_dir: Path, manifest: dict, errors: list[str], allow_legacy: bool = False) -> None:
    path = run_dir / "metrics.csv"
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)
    except Exception as e:
        errors.append(f"metrics.csv 읽기 실패: {e}")
        return
    valid_headers = [_METRIC_COLS]
    if allow_legacy:
        valid_headers.append(_LEGACY_METRIC_COLS)
    _check(header in valid_headers, errors, "metrics.csv 헤더가 _METRIC_COLS와 다름")
    conds = list((manifest.get("config") or {}).get("conditions") or [])
    _check(len(rows) == len(conds), errors, f"metrics.csv 행 수 불일치: {len(rows)} != {len(conds)}")
    seen: list[str] = []
    for i, row in enumerate(rows, 1):
        if not row:
            continue
        if len(row) != len(header):
            errors.append(f"metrics.csv {i}행 열 수 불일치")
            continue
        seen.append(row[0])
        for col, value in zip(header[1:], row[1:]):
            if col == "s1_strongest_mode":
                continue
            _check(_parse_number(value), errors, f"metrics.csv {i}행 {col} 숫자 파싱 실패: {value!r}")
    _check(seen == conds, errors, f"metrics.csv condition 순서 불일치: {seen} != {conds}")


def _validate_comparisons(run_dir: Path, manifest: dict, errors: list[str]) -> None:
    path = run_dir / "comparisons.csv"
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames or []
            rows = list(reader)
    except Exception as e:
        errors.append(f"comparisons.csv 읽기 실패: {e}")
        return
    _check(header == _COMPARISON_COLS, errors, "comparisons.csv 헤더 불일치")
    cfg_conds = set((manifest.get("config") or {}).get("conditions") or [])
    ids = {r.get("id") for r in rows}
    if {"D1", "B", "C"} <= cfg_conds:
        _check("L1_D1_vs_B" in ids, errors, "주 비교 L1_D1_vs_B 누락")
        _check("S1_D1_vs_C" in ids, errors, "주 비교 S1_D1_vs_C 누락")
    primary = {"L1_D1_vs_B", "S1_D1_vs_C"}
    for row in rows:
        for col in ("estimate_a", "estimate_b", "diff", "ci_low", "ci_high", "p_raw", "p_holm"):
            _check(_parse_number(row.get(col, "")), errors, f"comparisons.csv {row.get('id')} {col} 파싱 실패")
        if row.get("id") not in primary:
            _check(row.get("p_holm", "") == "", errors,
                   f"비주 비교 {row.get('id')}에 p_holm 값이 있음")


def _validate_embeddings(run_dir: Path, manifest: dict, by_key: dict[str, dict], errors: list[str]) -> None:
    path = run_dir / "embeddings.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception as e:
        errors.append(f"embeddings.jsonl 읽기 실패: {e}")
        return
    _check(bool(lines), errors, "embeddings.jsonl이 비어 있음")
    dims: set[int] = set()
    seen_conditions: set[str] = set()
    for i, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            vec = row["vector"]
            dim = int(row["dim"])
        except Exception as e:
            errors.append(f"embeddings.jsonl {i}행 파싱 실패: {e}")
            continue
        _check(len(vec) == dim, errors, f"embeddings.jsonl {i}행 dim 불일치")
        _check(all(math.isfinite(float(v)) for v in vec), errors, f"embeddings.jsonl {i}행 유한값 아님")
        dims.add(dim)
        cond = row.get("condition")
        split = row.get("split")
        dialogue = row.get("dialogue_id")
        key = f"{dialogue}::{cond}"
        seen_conditions.add(cond)
        _check(key in by_key, errors, f"embeddings.jsonl {i}행 raw 대응 없음: {key}")
        if key in by_key:
            rec = by_key[key]
            _check(rec.get("split") == split, errors, f"embeddings.jsonl {i}행 split 불일치")
            _check(row.get("speaker_id") in (rec.get("speakers") or []),
                   errors, f"embeddings.jsonl {i}행 speaker_id 불일치")
            _check(str(row.get("turn_id", "")).startswith(f"{dialogue}_t"),
                   errors, f"embeddings.jsonl {i}행 turn_id 불일치")
    _check(len(dims) <= 1, errors, f"embeddings dim이 일관되지 않음: {sorted(dims)}")
    configured = set((manifest.get("config") or {}).get("conditions") or [])
    _check(configured <= seen_conditions, errors, "embeddings.jsonl에 설정 조건별 행이 없음")


def verify_run(run_dir: str | Path, *, strict_code: bool = False, allow_legacy: bool = False) -> dict[str, Any]:
    run_dir = Path(run_dir)
    errors: list[str] = []
    warnings: list[str] = []
    required = ("manifest.json", "config_resolved.json", "raw.jsonl", "metrics.csv", "comparisons.csv")
    for name in required:
        _check((run_dir / name).is_file(), errors, f"필수 파일 누락: {name}")
    if not (run_dir / "manifest.json").is_file():
        return {"ok": False, "errors": errors, "warnings": warnings}
    try:
        manifest = _load_json(run_dir / "manifest.json")
        resolved = _load_json(run_dir / "config_resolved.json")
    except Exception as e:
        errors.append(f"manifest/config JSON 읽기 실패: {e}")
        return {"ok": False, "errors": errors, "warnings": warnings}

    artifacts = manifest.get("artifacts") or {}
    if not artifacts:
        if not allow_legacy:
            errors.append("구버전 산출물: artifacts 항목 없음")
    else:
        required_artifacts = {
            "raw.jsonl", "metrics.csv", "comparisons.csv",
            "config_resolved.json", "report.md", "embeddings.jsonl",
        }
        _check(required_artifacts <= set(artifacts), errors, "artifacts에 필수 파일이 빠짐")
        for name, spec in artifacts.items():
            path = run_dir / name
            _check(path.is_file(), errors, f"artifacts 파일 누락: {name}")
            if not path.is_file() or not isinstance(spec, dict):
                continue
            try:
                _check(spec.get("sha256") == _sha256(path), errors, f"artifacts sha256 불일치: {name}")
                _check(int(spec.get("bytes")) == path.stat().st_size, errors, f"artifacts bytes 불일치: {name}")
            except Exception as e:
                errors.append(f"artifacts 검증 실패 {name}: {e}")

    expected_protocol = protocol_hash(manifest.get("config") or {})
    _check(manifest.get("protocol_hash") == expected_protocol, errors, "manifest.protocol_hash와 manifest.config 불일치")
    _check(manifest.get("protocol_hash") == protocol_hash(resolved), errors,
           "manifest.protocol_hash와 config_resolved.json 불일치")
    current_code = code_hash()
    recorded_code = str(manifest.get("code_hash", ""))
    if recorded_code != current_code:
        warnings.append(f"code_hash 불일치: 기록={recorded_code} 현재={current_code}")
        if strict_code:
            errors.append("strict-code: code_hash 불일치")
    _check(len(recorded_code) == 64 and all(c in "0123456789abcdef" for c in recorded_code.lower()),
           errors, "manifest.code_hash가 64자 hex가 아님")

    records, by_key = _validate_raw(run_dir, manifest, errors, warnings)
    _validate_metrics(run_dir, manifest, errors, allow_legacy=allow_legacy)
    _validate_comparisons(run_dir, manifest, errors)
    if artifacts:
        _validate_embeddings(run_dir, manifest, by_key, errors)
    elif not allow_legacy:
        errors.append("신규 run에 embeddings.jsonl이 없음")
    return {"ok": not errors, "errors": errors, "warnings": warnings,
            "run_id": manifest.get("run_id"), "records": len(records)}


def _git(root: Path, args: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def freeze_protocol(config_path: str | Path, tag: str, root: str | Path | None = None) -> dict[str, Any]:
    root_path = Path(root or Path(__file__).resolve().parent.parent).resolve()
    path = Path(config_path)
    if not path.is_absolute():
        path = root_path / path
    path = path.resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    rc, status, _ = _git(root_path, ["status", "--porcelain"])
    if rc != 0:
        return {"ok": False, "errors": ["git status 실패"]}
    if status:
        return {"ok": False, "errors": ["작업 트리가 dirty라 protocol freeze를 거부함"], "dirty": True}
    _, commit, _ = _git(root_path, ["rev-parse", "HEAD"])
    _, branch, _ = _git(root_path, ["rev-parse", "--abbrev-ref", "HEAD"])
    _, existing, _ = _git(root_path, ["tag", "-l", tag])
    if existing:
        return {"ok": False, "errors": [f"태그가 이미 존재함(이동하지 않음): {tag}"]}
    ph = protocol_hash(cfg)
    ch = code_hash()
    msg = f"protocol_hash={ph} code_hash={ch} commit={commit}"
    proc = subprocess.run(
        ["git", "-C", str(root_path), "tag", "-a", tag, "-m", msg],
        capture_output=True, text=True,
    )
    if proc.returncode:
        return {"ok": False, "errors": [proc.stderr.strip() or "git tag 실패"]}
    return {"ok": True, "protocol_hash": ph, "code_hash": ch, "commit": commit,
            "branch": branch, "tag": tag, "dirty": False}


def expect_tag(run_dir: str | Path, tag: str, root: str | Path | None = None) -> dict[str, Any]:
    run_path = Path(run_dir)
    manifest = _load_json(run_path / "manifest.json")
    root_path = Path(root or Path(__file__).resolve().parent.parent)
    rc, tag_commit, err = _git(root_path, ["rev-parse", f"{tag}^{{}}"])
    if rc:
        return {"ok": False, "errors": [err or f"태그 없음: {tag}"]}
    config_path = Path(str(manifest.get("config_path", "")))
    try:
        rel = config_path.resolve().relative_to(root_path.resolve()).as_posix()
    except Exception:
        rel = f"configs/{config_path.name}"
    rc, content, err = _git(root_path, ["show", f"{tag}:{rel}"])
    if rc:
        return {"ok": False, "errors": [f"태그의 설정 읽기 실패: {err or rel}"]}
    cfg = yaml.safe_load(content)
    errors: list[str] = []
    _check(manifest.get("protocol_hash") == protocol_hash(cfg), errors, "run protocol_hash가 tag 설정과 다름")
    _check((manifest.get("git") or {}).get("commit") == tag_commit, errors,
           "run manifest.git.commit이 tag commit과 다름")
    return {"ok": not errors, "errors": errors, "tag": tag, "tag_commit": tag_commit}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="voicedeid 산출물·프로토콜 검증")
    ap.add_argument("--run-dir")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict-code", action="store_true")
    ap.add_argument("--allow-legacy", action="store_true")
    ap.add_argument("--expect-tag")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--config")
    ap.add_argument("--tag", default="protocol-v1")
    args = ap.parse_args(argv)

    if args.freeze:
        if not args.config:
            ap.error("--freeze에는 --config가 필요합니다")
        result = freeze_protocol(args.config, args.tag)
    elif args.run_dir:
        result = verify_run(args.run_dir, strict_code=args.strict_code, allow_legacy=args.allow_legacy)
        if args.expect_tag and result.get("ok"):
            tag_result = expect_tag(args.run_dir, args.expect_tag)
            result["tag"] = tag_result
            if not tag_result.get("ok"):
                result["ok"] = False
                result.setdefault("errors", []).extend(tag_result.get("errors", []))
    else:
        ap.error("--run-dir 또는 --freeze가 필요합니다")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if result.get("ok"):
            print("OK")
        else:
            print("FAIL")
        for warning in result.get("warnings", []):
            print(f"경고: {warning}")
        for error in result.get("errors", []):
            print(f"- {error}")
        if result.get("tag") and isinstance(result["tag"], dict):
            print(f"tag: {result['tag'].get('tag_commit', '확인 실패')}")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
