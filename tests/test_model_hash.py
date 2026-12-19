import json

from voicedeid import manifest


def test_enrich_faster_whisper_weight_hash_and_cache_hit(tmp_path, monkeypatch):
    weight = (
        tmp_path / "cache" / "huggingface" / "models--Systran--faster-whisper-small"
        / "snapshots" / "abc123" / "model.bin"
    )
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"fake-whisper-weight")
    cfg = {"asr": {"pipeline": {"model": "small"}, "eval": {"model": "large-v3"}}}
    models = {"asr_pipeline": {"id": "faster-whisper:small", "backend": "faster_whisper"}}
    first = manifest.enrich_model_infos(models, tmp_path, cfg)
    assert first["asr_pipeline"]["weights_sha256"] == manifest.sha256_file(weight)
    assert first["asr_pipeline"]["snapshot_revision"] == "abc123"
    cache = json.loads((tmp_path / "cache" / "sha256_cache.json").read_text(encoding="utf-8"))
    assert cache

    def fail_hash(_path):
        raise AssertionError("cache miss")

    monkeypatch.setattr(manifest, "sha256_file", fail_hash)
    second = manifest.enrich_model_infos(models, tmp_path, cfg)
    assert second["asr_pipeline"]["weights_sha256"] == first["asr_pipeline"]["weights_sha256"]


def test_enrich_missing_weight_is_null(tmp_path):
    # The real small model may exist in the developer's global HF cache after a
    # pilot. Use a deliberately absent model name so this test is environment
    # independent.
    models = {"asr_pipeline": {"id": "faster-whisper:not-installed-test", "backend": "faster_whisper"}}
    out = manifest.enrich_model_infos(
        models, tmp_path, {"asr": {"pipeline": {"model": "not-installed-test"}}
    })
    assert out["asr_pipeline"]["weights_sha256"] is None


def test_edge_cache_digest_is_deterministic_and_mtime_independent(tmp_path):
    cache = tmp_path / "tts"
    cache.mkdir()
    (cache / "b.npy").write_bytes(b"b")
    (cache / "a.npy").write_bytes(b"a")
    (cache / "a.json").write_text(json.dumps({"voice": "ko-KR-SunHiNeural"}), encoding="utf-8")
    first = manifest._edge_cache_info(cache)
    (cache / "a.npy").touch()
    second = manifest._edge_cache_info(cache)
    assert first["weights_sha256"] == second["weights_sha256"]
    assert first["cache_file_count"] == 3
    assert first["voices"] == ["ko-KR-SunHiNeural"]


def test_environment_info_extended_keys_are_safe():
    env = manifest.environment_info()
    assert isinstance(env["pip_freeze"], list)
    assert env["pip_freeze"] == sorted(env["pip_freeze"], key=str.casefold)
    assert isinstance(env["torch"], dict)
    assert isinstance(env["packages"], dict)
    assert set(env["os"]) >= {"system", "release", "version"}
    assert set(env["cpu"]) >= {"processor", "machine", "count"}
