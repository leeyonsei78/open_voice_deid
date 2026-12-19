import json
import subprocess

import yaml

from voicedeid.manifest import code_hash, protocol_hash
from voicedeid.verify import expect_tag, freeze_protocol


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True)


def test_freeze_and_expect_tag(tmp_path):
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "config", "user.name", "test")
    cfg_path = tmp_path / "configs" / "final.yaml"
    cfg_path.parent.mkdir()
    cfg = {"seed": 1, "conditions": ["A", "D1"]}
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "protocol")
    frozen = freeze_protocol("configs/final.yaml", "protocol-v1", root=tmp_path)
    assert frozen["ok"]
    commit = subprocess.check_output(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], text=True).strip()
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({
        "protocol_hash": protocol_hash(cfg),
        "config_path": str(cfg_path),
        "git": {"commit": commit},
    }), encoding="utf-8")
    assert expect_tag(run, "protocol-v1", root=tmp_path)["ok"]
    data = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    data["protocol_hash"] = "0" * 64
    (run / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    assert not expect_tag(run, "protocol-v1", root=tmp_path)["ok"]
