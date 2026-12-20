from pathlib import Path

import yaml

from voicedeid.run_experiment import run_experiment


ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_main_cpu_configs_only_change_detection_llm():
    rule = _load("main_cpu_rule.yaml")
    llm = _load("main_cpu_llm.yaml")
    rule_llm = rule["detection"].pop("llm")
    llm_llm = llm["detection"].pop("llm")
    assert rule == llm
    assert rule_llm["enabled"] is False
    assert llm_llm["enabled"] is True
    assert rule["data"] == {"n_train": 30, "n_test": 24}
    assert llm["data"] == {"n_train": 30, "n_test": 24}


def test_vc_alpha_cli_override_is_recorded(tmp_path):
    cfg = {
        "run_name": "alpha",
        "project": "voice-deid-pilot",
        "seed": 7,
        "runs_dir": str(tmp_path),
        "data": {"n_train": 1, "n_test": 1},
        "audio": {"sample_rate": 16000, "turn_gap_s": 0.1},
        "tts": {"backend": "mock"},
        "asr": {
            "pipeline": {"backend": "mock"},
            "eval": {"backend": "mock"},
        },
        "detection": {"llm": {"enabled": False}},
        "redaction": {"method": "silence", "length_normalization": {"enabled": False}},
        "vc": {"backend": "mock", "alpha": 0.9},
        "conditions": ["A"],
        "embedding": {"backend": "spectral"},
        "scoring": {"bootstrap_n": 10, "eer_bootstrap_n": 10, "s1_attack_modes": ["lazy_informed"]},
        "max_retries": 0,
    }
    config = tmp_path / "alpha.yaml"
    config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    out = Path(run_experiment(config, run_id="alpha070", verbose=False, vc_alpha=0.70))
    resolved = yaml.safe_load((out / "config_resolved.json").read_text(encoding="utf-8"))
    assert resolved["vc"]["alpha"] == 0.70
