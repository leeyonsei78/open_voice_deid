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
import platform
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
    status = _run(["status", "--porcelain"])
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    remote = _run(["remote", "-v"])
    return {
        "commit": commit or "unknown",
        "branch": branch or "unknown",
        "dirty": bool(status) if status is not None else None,
        "has_remote": bool(remote),
    }


def environment_info() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "voicedeid": __version__,
    }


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
