"""평가 기록 공개 아카이브를 만든다 (원음 제외, 표준 라이브러리만 사용).

    python scripts/make_archive.py --out dist/open_voice_deid_eval_v1.zip \\
        --runs main_cpu_rule_v1 main_cpu_llm_v1 zeroth_s2_a090 zeroth_s2_a080 zeroth_s2_a070

- 포함: manifest.json, config_resolved.json, metrics.csv, comparisons.csv, report.md,
  analysis.md(있으면), raw.jsonl(기본 포함), embeddings.jsonl(기본 포함),
  llm_calls.jsonl(있으면 0바이트여도 포함)
- 제외: 원음(*.wav), data/, cache/, 모델 가중치
- 생성물: <out>.zip, <out>.zip.sha256, 아카이브 내 SHA256SUMS.txt·
  archive_manifest.json·README.md·LICENSE·DATA_LICENSE.md
- 개인 경로(예: C:\\Users\\...)나 이메일 주소가 텍스트 산출물에 보이면 경고한다.
  --strict 를 주면 경고가 있을 때 아카이브를 만들지 않는다.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL_VERSION = "archive-v1"
FIXED_ZIP_TIME = (2026, 12, 23, 0, 0, 0)

REQUIRED = ("manifest.json", "config_resolved.json", "metrics.csv", "comparisons.csv", "report.md")
OPTIONAL = ("analysis.md", "llm_calls.jsonl")
DEFAULT_RAW = "raw.jsonl"
DEFAULT_EMBEDDINGS = "embeddings.jsonl"
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".md", ".txt"}

SENSITIVE_PATTERNS = (
    re.compile(r"[A-Za-z]:\\\\Users\\\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    re.compile(r"/home/[A-Za-z0-9._-]+/"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(args: list[str]) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def _scan_text(name: str, data: bytes) -> list[str]:
    suffix = Path(name).suffix.lower()
    if suffix not in TEXT_SUFFIXES:
        return []
    try:
        text = data.decode("utf-8-sig", errors="ignore")
    except Exception:
        return []
    hits = []
    for pattern in SENSITIVE_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0)
            hits.append(f"{name}: {snippet}")
            break
    return hits


def _archive_readme(runs: list[dict], include_raw: bool, include_embeddings: bool) -> str:
    lines = [
        "# open_voice_deid — evaluation-record archive",
        "",
        "Companion evaluation records for the manuscript submitted to *Computer Speech & Language*",
        "(\"Redact, Then Convert: A Reproducible Evaluation of Combined Content Redaction and",
        "Voice Conversion for De-identifying Korean Insurance Call Recordings\").",
        "",
        "## What is here",
        "",
        "| run | roles | files | sha256 (manifest.json) |",
        "|---|---|---|---|",
    ]
    for item in runs:
        lines.append(
            f"| `{item['run_id']}` | {item.get('role', '')} | {', '.join(item['files'])} | "
            f"`{item['manifest_sha256'][:16]}…` |"
        )
    lines += [
        "",
        "Every file's SHA-256 is listed in `SHA256SUMS.txt`. The five main protocol runs",
        "(main_cpu_rule_v1, main_cpu_llm_v1, zeroth_s2_a090/a080/a070) were executed from the",
        "protocol tag `main-protocol-v1` (commit `8cb37a9f99d425b977bfa5b61e352c64c6501b5b`,",
        "clean working tree). Alpha-sensitivity runs (zeroth_s2_a060, zeroth_s2_a097), when",
        "included, were executed on branch `paper/csl-submission` with the same `voicedeid` code",
        "(`code_hash` unchanged). `manifest.json` records the protocol hash, code hash, git commit,",
        "model provenance (including the Ollama model digest) and artifact hashes.",
        "",
        "## What is NOT here",
        "",
        "- No audio waveforms (`*.wav`), no TTS cache, no model weights.",
        "- Zeroth-Korean audio (OpenSLR 40, CC BY 4.0) is not redistributed; only derived",
        "  evaluation records (ASR transcripts and embedding vectors) are included with attribution.",
        "- `raw.jsonl` is " + ("included" if include_raw else "excluded in this build") + " and `embeddings.jsonl` is " + ("included" if include_embeddings else "excluded in this build") + ".",
        "",
        "## Licence",
        "",
        "- Code: MIT (`LICENSE`).",
        "- Synthetic scripts and evaluation records: CC BY 4.0 (`DATA_LICENSE.md`).",
        "- The synthetic scripts are 100% fictional and contain no real personal data.",
        "",
        "## Reproduce the check",
        "",
        "```powershell",
        "python -m voicedeid.verify --run-dir <path-to-extracted-run-folder> --json",
        "python scripts/recompute_metrics.py --run-dir <path-to-extracted-run-folder>",
        "python scripts/make_analysis_report.py --run-dir <path-to-extracted-run-folder>",
        "```",
        "",
        "`verify` checks structure, protocol/config hashes and artifact SHA-256 values. Note that",
        "`code_hash` is compared with the current checkout: use a checkout at or after",
        "`main-protocol-v1` whose `voicedeid/*.py` files are unchanged.",
        "",
    ]
    return "\n".join(lines)


def make_archive(runs_dir: Path, out_path: Path, run_ids: list[str],
                 include_raw: bool = True, include_embeddings: bool = True,
                 strict: bool = False) -> dict:
    entries: list[tuple[str, bytes]] = []
    manifest_entries: list[dict] = []
    warnings: list[str] = []
    missing_required: list[str] = []

    roles = {
        "main_cpu_rule_v1": "main comparison (rule-based detector)",
        "main_cpu_llm_v1": "main comparison (rule + gemma4:26b detector)",
        "zeroth_s2_a090": "Zeroth-Korean speaker EER, alpha 0.90",
        "zeroth_s2_a080": "Zeroth-Korean speaker EER, alpha 0.80",
        "zeroth_s2_a070": "Zeroth-Korean speaker EER, alpha 0.70",
        "zeroth_s2_a060": "Zeroth-Korean speaker EER, alpha 0.60 (sensitivity)",
        "zeroth_s2_a097": "Zeroth-Korean speaker EER, alpha 0.97 (sensitivity)",
    }

    for run_id in run_ids:
        run_dir = runs_dir / run_id
        if not run_dir.is_dir():
            missing_required.append(f"{run_id}: run directory not found ({run_dir})")
            continue
        files: list[str] = []
        run_missing: list[str] = []
        for name in REQUIRED:
            p = run_dir / name
            if not p.is_file():
                run_missing.append(f"{run_id}: missing required file {name}")
            else:
                files.append(name)
        if include_raw:
            if (run_dir / DEFAULT_RAW).is_file():
                files.append(DEFAULT_RAW)
            else:
                run_missing.append(f"{run_id}: missing {DEFAULT_RAW}")
        if include_embeddings:
            if (run_dir / DEFAULT_EMBEDDINGS).is_file():
                files.append(DEFAULT_EMBEDDINGS)
            else:
                warnings.append(f"{run_id}: {DEFAULT_EMBEDDINGS} not included (missing)")
        for name in OPTIONAL:
            p = run_dir / name
            if name == "llm_calls.jsonl":
                # 규칙 전용 실행은 llm_calls.jsonl을 빈 파일로도 만들고 manifest.artifacts에 남긴다.
                if p.is_file():
                    files.append(name)
            elif p.is_file() and p.stat().st_size > 0:
                files.append(name)
            elif name == "analysis.md":
                warnings.append(f"{run_id}: analysis.md not found — run scripts/make_analysis_report.py first")
        if run_missing:
            missing_required.extend(run_missing)
            continue

        run_entries = []
        file_infos = []
        for name in files:
            data = (run_dir / name).read_bytes()
            run_entries.append((f"{run_id}/{name}", data))
            file_infos.append({"path": f"{run_id}/{name}", "bytes": len(data), "sha256": sha256_bytes(data)})
            for hit in _scan_text(f"{run_id}/{name}", data):
                warnings.append(f"sensitive pattern: {hit}")
        entries.extend(run_entries)

        manifest_bytes = (run_dir / "manifest.json").read_bytes()
        manifest_entries.append({
            "run_id": run_id,
            "role": roles.get(run_id, ""),
            "files": files,
            "manifest_sha256": sha256_bytes(manifest_bytes),
            "file_count": len(files),
            "total_bytes": sum(f["bytes"] for f in file_infos),
        })

    if missing_required:
        raise FileNotFoundError("; ".join(missing_required))
    if warnings:
        for w in warnings:
            print("WARNING:", w, file=sys.stderr)
        if strict:
            raise SystemExit("strict: sensitive-pattern or completeness warnings present; archive not written")

    # 부속 문서
    extra: list[tuple[str, bytes]] = []
    for name in ("LICENSE", "DATA_LICENSE.md"):
        p = ROOT / name
        if p.is_file():
            extra.append((name, p.read_bytes()))
        else:
            warnings.append(f"repository file missing: {name}")
    readme = _archive_readme(manifest_entries, include_raw, include_embeddings)
    extra.append(("README.md", readme.encode("utf-8")))

    all_entries = extra + entries
    sums_lines = [f"{sha256_bytes(data)}  {name}" for name, data in all_entries]
    sums_bytes = ("\n".join(sums_lines) + "\n").encode("utf-8")
    archive_manifest = {
        "tool": TOOL_VERSION,
        "created_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": {
            "repository": "https://github.com/leeyonsei78/open_voice_deid",
            "commit": _git(["rev-parse", "HEAD"]),
            "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
            "protocol_tag": "main-protocol-v1",
            "protocol_tag_commit": "8cb37a9f99d425b977bfa5b61e352c64c6501b5b",
        },
        "runs": manifest_entries,
        "options": {"include_raw": include_raw, "include_embeddings": include_embeddings},
        "files": [{"path": name, "bytes": len(data), "sha256": sha256_bytes(data)} for name, data in all_entries]
        + [{"path": "SHA256SUMS.txt", "bytes": len(sums_bytes), "sha256": sha256_bytes(sums_bytes)}],
        "license": {"code": "MIT", "synthetic_data_and_records": "CC BY 4.0"},
        "doi": None,
    }
    am_bytes = (json.dumps(archive_manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    final_entries = all_entries + [("SHA256SUMS.txt", sums_bytes), ("archive_manifest.json", am_bytes)]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name, data in final_entries:
            info = zipfile.ZipInfo(name, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)

    zip_sha = _sha256_file(out_path)
    sha_path = out_path.with_name(out_path.name + ".sha256")
    sha_path.write_text(f"{zip_sha}  {out_path.name}\n", encoding="utf-8")
    return {
        "archive": str(out_path),
        "archive_sha256": zip_sha,
        "sha256_file": str(sha_path),
        "runs": [m["run_id"] for m in manifest_entries],
        "file_count": len(final_entries),
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="open_voice_deid 평가 기록 공개 아카이브 생성")
    ap.add_argument("--out", required=True, help="출력 zip 경로 (예: dist/open_voice_deid_eval_v1.zip)")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"), help="run 폴더 상위 디렉터리 (기본: <repo>/runs)")
    ap.add_argument("--runs", nargs="+", required=True, help="포함할 run_id 목록")
    ap.add_argument("--no-raw", action="store_true", help="raw.jsonl 제외")
    ap.add_argument("--no-embeddings", action="store_true", help="embeddings.jsonl 제외")
    ap.add_argument("--strict", action="store_true", help="경고가 있으면 아카이브를 만들지 않음")
    args = ap.parse_args(argv)

    result = make_archive(
        Path(args.runs_dir), Path(args.out), list(args.runs),
        include_raw=not args.no_raw, include_embeddings=not args.no_embeddings, strict=args.strict,
    )
    print(f"archive: {result['archive']}")
    print(f"sha256:  {result['archive_sha256']}")
    print(f"sha256 file: {result['sha256_file']}")
    print(f"runs: {', '.join(result['runs'])}")
    print(f"files in archive: {result['file_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
