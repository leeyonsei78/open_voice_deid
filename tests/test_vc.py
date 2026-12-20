import numpy as np
import pytest

from voicedeid.asr import MockAsr
from voicedeid.vc import (
    FreeVcAdapter,
    KnnVcAdapter,
    McAdamsAnonymizer,
    MockVcAnonymizer,
    NoAnonymizer,
    VcBackendError,
    build_anonymizer,
    levinson_durbin,
    peaking_biquad,
)


def _speechish(n=16000 * 2, sr=16000):
    """포먼트 비슷한 공명을 가진 잡음+고조파 신호 (실제 음성 아님)."""
    rng = np.random.default_rng(0)
    t = np.arange(n) / sr
    x = 0.15 * np.sin(2 * np.pi * 140 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    x = x + 0.05 * rng.standard_normal(n)
    from scipy import signal
    b, a = signal.iirpeak(700 / (sr / 2), 8)
    y = x + 2.0 * signal.lfilter(b, a, x)
    b2, a2 = signal.iirpeak(1800 / (sr / 2), 10)
    y = y + 1.0 * signal.lfilter(b2, a2, y)
    return y.astype(np.float32)


def test_levinson_durbin_basic():
    # AR(1) 정현파 자기상관 -> 계수 유한, a[0]=1
    x = _speechish(4000).astype(np.float64)
    r = np.array([np.dot(x[: len(x) - k], x[k:]) for k in range(17)])
    a = levinson_durbin(r, 16)
    assert a[0] == 1.0 and np.all(np.isfinite(a))


def test_no_anonymizer_identity_copy():
    x = _speechish(4000)
    y = NoAnonymizer().process(x, 16000)
    assert np.array_equal(x, y) and y is not x


def test_mcadams_preserves_length_finite_and_changes_spectrum():
    sr = 16000
    x = _speechish(sr)
    vc = McAdamsAnonymizer(alpha=0.9, lpc_order=16, frame_len=512, hop_len=128)
    y = vc.process(x, sr)
    assert len(y) == len(x) and y.dtype == np.float32
    assert np.all(np.isfinite(y))
    assert np.isclose(np.sqrt(np.mean(x.astype(np.float64) ** 2)),
                      np.sqrt(np.mean(y.astype(np.float64) ** 2)), rtol=1e-4)
    # 스펙트럼 봉투가 바뀐다 (상관이 1이 아님)
    n = min(len(x), len(y))
    spec_x = np.abs(np.fft.rfft(x[:n] * np.hanning(n)))
    spec_y = np.abs(np.fft.rfft(y[:n] * np.hanning(n)))
    corr = float(np.corrcoef(spec_x, spec_y)[0, 1])
    assert corr < 0.98
    # 결정적
    assert np.array_equal(y, vc.process(x, sr))


def test_mcadams_per_utterance_jitter_changes_each_segment():
    sr = 16000
    x = _speechish(sr)
    vc = McAdamsAnonymizer(alpha=0.9, per_utterance_jitter=0.08)
    rng = np.random.default_rng(1)
    y = vc.process(x, sr, rng=rng, segment_bounds=[(0.0, 0.5), (0.5, 1.0)])
    z = vc.process(x, sr, rng=np.random.default_rng(1), segment_bounds=[(0.0, 0.5), (0.5, 1.0)])
    assert np.array_equal(y, z)
    # 두 구간이 같은 alpha 로 처리되지 않는다 (다른 잡음 구간에서 두 번 처리한 것과 비교)
    w = McAdamsAnonymizer(alpha=0.9)
    seg0 = w.process(x[: sr // 2], sr)
    assert not np.allclose(y[: sr // 2], seg0, atol=1e-3)


def test_peaking_biquad_gain_and_mock_vc_decode_stays_exact(small_test_dialogue, small_test_audio, clean_asr):
    b, a = peaking_biquad(1000.0, 6.0, 1.0, 16000)
    assert np.all(np.isfinite(b)) and np.all(np.isfinite(a))
    x = _speechish(4000)
    y = MockVcAnonymizer().process(x, 16000, rng=np.random.default_rng(0), segment_bounds=[(0.0, 0.25)])
    assert len(y) == len(x) and np.all(np.isfinite(y))
    # mock 톤 코덱 해독이 유지된다
    audio, sr = small_test_audio
    y2 = MockVcAnonymizer().process(audio, sr, rng=np.random.default_rng(5),
                                    segment_bounds=[(t.start, t.end) for t in small_test_dialogue.turns])
    ref = " ".join(t.text for t in small_test_dialogue.turns)
    assert clean_asr.transcribe(y2, sr).text == ref


def test_adapters_placeholder_and_builder():
    for adapter in (KnnVcAdapter(), FreeVcAdapter()):
        assert adapter.model_info()["license"] == "MIT"
        with pytest.raises(VcBackendError, match="runtime"):
            adapter.process(np.zeros(160, dtype=np.float32), 16000)
    assert isinstance(build_anonymizer({"backend": "none"}), NoAnonymizer)
    assert isinstance(build_anonymizer({"backend": "mcadams"}), McAdamsAnonymizer)
    assert isinstance(build_anonymizer({"backend": "mock"}), MockVcAnonymizer)
    with pytest.raises(ValueError):
        build_anonymizer({"backend": "unknown"})


def test_external_vc_preserves_length_and_is_deterministic():
    def processor(audio, sr, reference=None):
        return np.asarray(audio[:-7:2], dtype=np.float32), sr // 2

    adapter = KnnVcAdapter(processor=processor, reference_pool=["r0", "r1"])
    x = np.linspace(-1, 1, 1001, dtype=np.float32)
    y1 = adapter.process(x, 16000, rng=np.random.default_rng(5))
    y2 = adapter.process(x, 16000, rng=np.random.default_rng(5))
    assert y1.shape == x.shape and np.all(np.isfinite(y1))
    assert np.array_equal(y1, y2)
    assert adapter.model_info()["last_meta"]["output_samples"] == len(x)
