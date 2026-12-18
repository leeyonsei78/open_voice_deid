import json

from voicedeid.manifest import (
    RunManifest,
    code_hash,
    collect_model_infos,
    environment_info,
    git_info,
    protocol_hash,
    sha256_file,
)
from voicedeid.schema import canonical_json


def test_protocol_hash_deterministic_and_sensitive_to_config():
    cfg1 = {"seed": 1, "vc": {"alpha": 0.9}, "conditions": ["A", "D1"]}
    cfg2 = {"conditions": ["A", "D1"], "vc": {"alpha": 0.9}, "seed": 1}  # 키 순서만 다름
    cfg3 = {"seed": 1, "vc": {"alpha": 0.8}, "conditions": ["A", "D1"]}
    assert protocol_hash(cfg1) == protocol_hash(cfg2)
    assert protocol_hash(cfg1) != protocol_hash(cfg3)
    assert len(protocol_hash(cfg1)) == 64
    assert canonical_json(cfg1) == canonical_json(cfg2)


def test_code_hash_and_environment():
    h = code_hash()
    assert len(h) == 64 and h == code_hash()
    env = environment_info()
    assert "python" in env and "numpy" in env and "platform" in env


def test_git_info_keys():
    info = git_info(".")
    assert set(info) >= {"commit", "branch", "dirty", "has_remote"}


def test_collect_model_infos_and_sha(tmp_path):
    class B:
        def model_info(self):
            return {"id": "stub", "revision": "1"}

    infos = collect_model_infos({"a": B(), "none": None, "bad": object()})
    assert infos["a"]["id"] == "stub" and "none" not in infos and "bad" not in infos
    p = tmp_path / "w.bin"
    p.write_bytes(b"abc")
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_run_manifest_save(tmp_path):
    m = RunManifest(run_id="r1", created_at="t", config_path="c", config={"a": 1}, protocol_hash="p",
                    code_hash="c", git={}, environment={}, seed=1)
    p = tmp_path / "manifest.json"
    m.save(p)
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["run_id"] == "r1" and d["seed"] == 1 and "100% 허구" in d["fictional_notice"]
