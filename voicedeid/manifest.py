"""실행 manifest — 재현성 기록.

- git commit, 설정 정규화 JSON 의 sha256(protocol_hash), 코드 해시
- 모델 이름·리비전·가중치 해시(가능한 범위)
- 환경(python, 라이브러리 버전, 플랫폼), 시각, seed
- 실패·재시도 기록(failures)
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import importlib.metadata as _metadata
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from . import __version__
from .schema import canonical_json


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def protocol_hash(config: dict) -> str:
    """설정 정규화 JSON 의 sha256 (프로토콜 해시)."""
    return sha256_bytes(canonical_json(config).encode("utf-8"))


def code_hash(package_dir: str | Path | None = None) -> str:
    """패키지 .py 파일들의 내용 해시(경로 제외, 파일명+내용 정렬)."""
    pdir = Path(package_dir) if package_dir else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(pdir.glob("*.py")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def git_info(root: str | Path) -> dict:
    root = str(root)

    def _run(args: list[str]) -> str | None:
        try:
            out = subprocess.run(["git", "-C", root] + args, capture_output=True, text=True, timeout=10)
            if out.returncode != 0:
                return None
            return out.stdout.strip()
        except Exception:
            return None

    commit = _run(["rev-parse", "HEAD"])
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    remote = _run(["remote", "-v"])

    def _tracked_dirty() -> bool | None:
        try:
            worktree = subprocess.run(
                ["git", "-C", root, "diff", "--quiet"],
                capture_output=True,
                timeout=10,
            )
            index = subprocess.run(
                ["git", "-C", root, "diff", "--cached", "--quiet"],
                capture_output=True,
                timeout=10,
            )
            if worktree.returncode not in (0, 1) or index.returncode not in (0, 1):
                return None
            return worktree.returncode == 1 or index.returncode == 1
        except Exception:
            return None

    def _count_other_files(*args: str) -> int | None:
        try:
            proc = subprocess.run(
                ["git", "-C", root, *args, "-z"],
                capture_output=True,
                timeout=10,
            )
            if proc.returncode != 0:
                return None
            return len([item for item in proc.stdout.split(b"\0") if item])
        except Exception:
            return None

    tracked_dirty = _tracked_dirty()
    untracked_files = _count_other_files("ls-files", "--others", "--exclude-standard")
    ignored_files = _count_other_files(
        "ls-files", "--others", "--ignored", "--exclude-standard",
    )
    return {
        "commit": commit or "unknown",
        "branch": branch or "unknown",
        # Ignore untracked/ignored run artifacts for the reproducibility dirty flag.
        "dirty": tracked_dirty,
        "tracked_dirty": tracked_dirty,
        "untracked_files": untracked_files,
        "ignored_files": ignored_files,
        "untracked_files_total": (
            (untracked_files or 0) + (ignored_files or 0)
            if untracked_files is not None and ignored_files is not None
            else None
        ),
        "has_remote": bool(remote),
    }


def environment_info() -> dict:
    """실행 환경을 best-effort로 수집한다.

    선택 의존성·CUDA·ffmpeg가 없어도 manifest 기록 때문에 실행이 중단되지
    않도록 각 항목을 독립적으로 수집한다.
    """
    try:
        freeze = sorted(
            {
                f"{dist.metadata.get('Name', dist.name)}=={dist.version}"
                for dist in _metadata.distributions()
                if dist.metadata.get("Name") or dist.name
            },
            key=str.casefold,
        )
    except Exception:
        freeze = []

    torch_info: dict[str, Any]
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        gpu_names: list[str] = []
        gpu_memory: list[int] = []
        if cuda_available:
            for i in range(torch.cuda.device_count()):
                gpu_names.append(str(torch.cuda.get_device_name(i)))
                try:
                    gpu_memory.append(round(torch.cuda.get_device_properties(i).total_memory / 1024 / 1024))
                except Exception:
                    continue
        torch_info = {
            "installed": True,
            "version": getattr(torch, "__version__", None),
            "cuda_available": cuda_available,
            "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
            "cudnn": _safe_torch_cudnn(torch),
            "gpu_names": gpu_names,
            "gpu_total_memory_mb": gpu_memory,
        }
    except Exception:
        torch_info = {"installed": False}

    os_info = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
    }
    cpu_info: dict[str, Any] = {
        "processor": platform.processor(),
        "machine": platform.machine(),
        "count": os.cpu_count(),
    }
    ram_mb = _total_memory_mb()
    if ram_mb is not None:
        cpu_info["total_memory_mb"] = ram_mb

    ffmpeg_line = None
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        try:
            proc = subprocess.run(
                [ffmpeg, "-version"], capture_output=True, text=True, timeout=10,
            )
            ffmpeg_line = (proc.stdout or proc.stderr).splitlines()[0] if (proc.stdout or proc.stderr) else None
        except Exception:
            pass

    def _version(name: str) -> str | None:
        try:
            return _metadata.version(name)
        except Exception:
            return None

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "voicedeid": __version__,
        "pip_freeze": freeze,
        "torch": torch_info,
        "os": os_info,
        "cpu": cpu_info,
        "ffmpeg": ffmpeg_line,
        "packages": {
            "faster_whisper": _version("faster-whisper"),
            "speechbrain": _version("speechbrain"),
            "edge_tts": _version("edge-tts"),
        },
    }


def _safe_torch_cudnn(torch: Any) -> int | None:
    try:
        return torch.backends.cudnn.version()
    except Exception:
        return None


def _total_memory_mb() -> int | None:
    """Windows/Linux에서 전체 RAM을 best-effort로 읽는다."""
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round(pages * page_size / 1024 / 1024)
    except Exception:
        pass
    if platform.system() == "Windows":
        try:
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_uint32),
                    ("memory_load", ctypes.c_uint32),
                    ("total_phys", ctypes.c_uint64),
                    ("avail_phys", ctypes.c_uint64),
                    ("total_page", ctypes.c_uint64),
                    ("avail_page", ctypes.c_uint64),
                    ("total_virtual", ctypes.c_uint64),
                    ("avail_virtual", ctypes.c_uint64),
                    ("avail_extended", ctypes.c_uint64),
                ]

            status = _Status()
            status.length = ctypes.sizeof(_Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.total_phys / 1024 / 1024)
        except Exception:
            pass
    return None


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass
class RunManifest:
    run_id: str
    created_at: str
    config_path: str
    config: dict
    protocol_hash: str
    code_hash: str
    git: dict
    environment: dict
    models: dict = field(default_factory=dict)
    seed: int = 0
    failures: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    actual_data: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, dict[str, Any]] = field(default_factory=dict)
    llm_stats: dict[str, Any] = field(default_factory=dict)
    llm_request: dict[str, Any] = field(default_factory=dict)
    run_status: str = "running"
    operational_events: list[dict[str, Any]] = field(default_factory=list)
    fictional_notice: str = "모든 대본·음성·개인정보 값은 100% 허구(합성)이며 실제 상담 음성·실제 개인정보를 포함하지 않는다."

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "config_path": self.config_path,
            "config": self.config,
            "protocol_hash": self.protocol_hash,
            "code_hash": self.code_hash,
            "git": self.git,
            "environment": self.environment,
            "models": self.models,
            "seed": self.seed,
            "failures": self.failures,
            "notes": self.notes,
            "actual_data": self.actual_data,
            "artifacts": self.artifacts,
            "llm_stats": self.llm_stats,
            "llm_request": self.llm_request,
            "run_status": self.run_status,
            "operational_events": self.operational_events,
            "fictional_notice": self.fictional_notice,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def collect_model_infos(objs: dict[str, Any]) -> dict:
    """백엔드 객체들의 model_info() 를 모아 기록한다."""
    out: dict[str, Any] = {}
    for name, obj in objs.items():
        if obj is None:
            continue
        fn = getattr(obj, "model_info", None)
        if callable(fn):
            try:
                out[name] = fn()
            except Exception as e:  # pragma: no cover
                out[name] = {"id": "unknown", "error": f"{type(e).__name__}: {e}"}
    return out


def verify_model_weights(paths: dict[str, str]) -> dict[str, str | None]:
    """명시한 가중치 파일들의 sha256 (없으면 None)."""
    out: dict[str, str | None] = {}
    for k, p in paths.items():
        try:
            out[k] = sha256_file(p)
        except Exception:
            out[k] = None
    return out


def _cached_sha256(path: Path, cache_file: Path) -> str:
    """대형 가중치 해시를 (path,size,mtime_ns) 키로 디스크 캐시한다."""
    try:
        cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    except Exception:
        cache = {}
    key = str(path.resolve())
    stat = path.stat()
    entry = cache.get(key)
    if (
        isinstance(entry, dict)
        and entry.get("size") == stat.st_size
        and entry.get("mtime_ns") == stat.st_mtime_ns
        and isinstance(entry.get("sha256"), str)
    ):
        return entry["sha256"]
    value = sha256_file(path)
    cache[key] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": value}
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return value


def _find_whisper_weight(root: Path, model_name: str, download_root: str | None = None) -> tuple[Path | None, str | None]:
    bases: list[Path] = []
    if download_root:
        bases.append(Path(download_root))
    bases.extend(
        [
            root / "cache" / "huggingface",
            Path.home() / ".cache" / "huggingface" / "hub",
        ]
    )
    pattern = f"models--Systran--faster-whisper-{model_name}"
    for base in bases:
        direct = base / pattern / "snapshots"
        if not direct.exists():
            direct = base / pattern
        candidates = sorted(direct.glob("*/model.bin")) + sorted(direct.glob("model.bin"))
        if candidates:
            p = candidates[-1]
            parent = p.parent.name
            return p, parent if parent != pattern else None
    return None, None


def _edge_cache_info(cache_dir: Path) -> dict[str, Any]:
    files = sorted(p for p in cache_dir.glob("*") if p.is_file() and p.suffix in {".npy", ".json"})
    if not files:
        return {"weights_sha256": None, "tts_cache_sha256": None, "cache_file_count": 0, "voices": []}
    entries = [(p.name, sha256_file(p)) for p in files]
    digest = sha256_bytes(canonical_json(entries).encode("utf-8"))
    voices: set[str] = set()
    for p in files:
        if p.suffix != ".json":
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("voice"):
                voices.add(str(data["voice"]))
        except Exception:
            continue
    return {
        "weights_sha256": digest,
        "tts_cache_sha256": digest,
        "cache_file_count": len(files),
        "voices": sorted(voices),
    }


def enrich_model_infos(models: dict[str, Any], root: str | Path, cfg: dict) -> dict[str, Any]:
    """실행 후 모델 정보에 로컬 가중치·TTS 캐시 해시를 보강한다."""
    root = Path(root)
    cache_file = root / "cache" / "sha256_cache.json"
    out = json.loads(json.dumps(models, ensure_ascii=False))
    asr_cfg = cfg.get("asr", {}) if isinstance(cfg, dict) else {}
    for key in ("asr_pipeline", "asr_eval"):
        info = out.get(key)
        if not isinstance(info, dict) or info.get("backend") != "faster_whisper":
            continue
        name = str(info.get("id", "")).split(":", 1)[-1]
        subcfg = asr_cfg.get("pipeline" if key == "asr_pipeline" else "eval", {}) or {}
        weight, revision = _find_whisper_weight(root, name, subcfg.get("download_root"))
        if weight is not None:
            try:
                info["weights_sha256"] = _cached_sha256(weight, cache_file)
                info["weights_bytes"] = weight.stat().st_size
                info["snapshot_revision"] = revision
            except Exception as e:
                info["weights_sha256"] = None
                info["note"] = f"가중치 해시 실패: {type(e).__name__}: {e}"
        else:
            info.setdefault("weights_sha256", None)
            info.setdefault("note", "로컬 faster-whisper model.bin을 찾지 못함")

    ecapa = out.get("embedder")
    if isinstance(ecapa, dict) and ecapa.get("backend") == "speechbrain_ecapa":
        savedir = Path(str((cfg.get("embedding", {}) or {}).get("savedir", "cache/ecapa")))
        if not savedir.is_absolute():
            savedir = root / savedir
        candidates = sorted(
            [p for p in savedir.rglob("*") if p.is_file() and p.suffix.lower() in {".ckpt", ".pt", ".pth", ".bin"}],
            key=lambda p: p.name,
        )
        if candidates:
            try:
                main = candidates[0]
                ecapa["weights_sha256"] = _cached_sha256(main, cache_file)
                ecapa["weights_bytes"] = main.stat().st_size
                ecapa["weight_files"] = [p.name for p in candidates]
            except Exception as e:
                ecapa["weights_sha256"] = None
                ecapa["note"] = f"ECAPA 가중치 해시 실패: {type(e).__name__}: {e}"
        else:
            ecapa.setdefault("weights_sha256", None)
            ecapa.setdefault("note", "ECAPA 가중치 파일을 찾지 못함")

    tts = out.get("tts")
    if isinstance(tts, dict) and tts.get("backend") == "edge_tts":
        tts_cfg = cfg.get("tts", {}) or {}
        cache = Path(str(tts_cfg.get("cache_dir", "cache/tts")))
        if not cache.is_absolute():
            cache = root / cache
        tts.update(_edge_cache_info(cache))
    for info in out.values():
        if isinstance(info, dict) and info.get("backend") in {"mock", "spectral", "mcadams", "rule_lexicon", "mock_vc", "none"}:
            info.setdefault("note", "학습 가중치 없는 결정적 규칙/DSP")
    return out
