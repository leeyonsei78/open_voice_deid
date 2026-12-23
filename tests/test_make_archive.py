"""scripts/make_archive.py 단위 테스트 (stdlib만 사용)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_module():
    spec = importlib.util.spec_from_file_location("make_archive", ROOT / "scripts" / "make_archive.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_make_archive_pilot_run(tmp_path):
    mod = _load_module()
    out = tmp_path / "archive.zip"
    result = mod.make_archive(
        ROOT / "runs", out, ["pilot_cpu_limit6_v1"],
        include_raw=True, include_embeddings=False, strict=False,
    )
    assert out.is_file()
    assert result["archive_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    sha_file = out.with_name(out.name + ".sha256")
    assert sha_file.read_text(encoding="utf-8").startswith(result["archive_sha256"])

    with zipfile.ZipFile(out) as zf:
        names = set(zf.namelist())
        assert {"README.md", "LICENSE", "DATA_LICENSE.md", "SHA256SUMS.txt",
                "archive_manifest.json"} <= names
        assert "pilot_cpu_limit6_v1/manifest.json" in names
        assert "pilot_cpu_limit6_v1/metrics.csv" in names
        assert "pilot_cpu_limit6_v1/comparisons.csv" in names
        assert "pilot_cpu_limit6_v1/raw.jsonl" in names
        assert "pilot_cpu_limit6_v1/embeddings.jsonl" not in names
        assert not any(n.endswith(".wav") for n in names)
        for line in zf.read("SHA256SUMS.txt").decode("utf-8").splitlines():
            digest, path = line.split("  ", 1)
            assert hashlib.sha256(zf.read(path)).hexdigest() == digest


def test_make_archive_includes_empty_llm_calls(tmp_path):
    mod = _load_module()
    src = ROOT / "runs" / "pilot_cpu_limit6_v1"
    run_dir = tmp_path / "runs" / "pilot_cpu_limit6_v1"
    run_dir.mkdir(parents=True)
    for name in ("manifest.json", "config_resolved.json", "metrics.csv",
                 "comparisons.csv", "report.md", "raw.jsonl"):
        shutil.copyfile(src / name, run_dir / name)
    (run_dir / "llm_calls.jsonl").write_bytes(b"")

    out = tmp_path / "archive.zip"
    result = mod.make_archive(
        tmp_path / "runs", out, ["pilot_cpu_limit6_v1"],
        include_raw=True, include_embeddings=False, strict=False,
    )
    assert out.is_file()
    with zipfile.ZipFile(out) as zf:
        names = set(zf.namelist())
        assert "pilot_cpu_limit6_v1/llm_calls.jsonl" in names
        assert zf.read("pilot_cpu_limit6_v1/llm_calls.jsonl") == b""
        archive_manifest = json.loads(zf.read("archive_manifest.json").decode("utf-8"))
    assert result["runs"] == ["pilot_cpu_limit6_v1"]
    assert "llm_calls.jsonl" in archive_manifest["runs"][0]["files"]


def test_make_archive_missing_run_raises(tmp_path):
    mod = _load_module()
    try:
        mod.make_archive(ROOT / "runs", tmp_path / "x.zip", ["no_such_run"], strict=False)
    except FileNotFoundError as exc:
        assert "no_such_run" in str(exc)
    else:
        raise AssertionError("missing run should raise FileNotFoundError")
