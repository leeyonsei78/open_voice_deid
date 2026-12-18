import numpy as np
import pytest

from voicedeid.redact import merge_intervals, redact_audio
from voicedeid.schema import RedactionInterval


def _tone(n=16000, sr=16000):
    t = np.arange(n) / sr
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_merge_intervals():
    assert merge_intervals([(0.5, 1.0), (0.9, 1.4), (2.0, 2.5)]) == [(0.5, 1.4), (2.0, 2.5)]
    assert merge_intervals([(0.0, 0.5), (0.5, 1.0)]) == [(0.0, 1.0)]
    assert merge_intervals([(0.0, 0.5), (0.55, 1.0)], gap_s=0.1) == [(0.0, 1.0)]
    assert merge_intervals([(1.0, 0.5)]) == []


def test_silence_zeroes_interval_and_preserves_length():
    sr = 16000
    x = _tone(sr)
    ivs = [RedactionInterval(0.25, 0.75, method="silence")]
    y, res = redact_audio(x, sr, ivs, method="silence")
    assert len(y) == len(x) and y.dtype == np.float32
    s, e = int(0.25 * sr), int(0.75 * sr)
    assert np.all(y[s:e] == 0.0)
    assert np.array_equal(y[:s], x[:s]) and np.array_equal(y[e:], x[e:])
    # 원본은 바뀌지 않는다
    assert np.any(x[s:e] != 0.0)
    assert len(res.intervals) == 1 and res.method == "silence"


def test_beep_and_substitute_finite_and_nonzero():
    sr = 16000
    x = np.zeros(sr, dtype=np.float32)
    for method in ("beep", "substitute"):
        y, _ = redact_audio(x, sr, [RedactionInterval(0.2, 0.6, method=method)], method=method, seed=3)
        s, e = int(0.2 * sr), int(0.6 * sr)
        assert np.all(np.isfinite(y)) and len(y) == len(x)
        assert np.any(y[s:e] != 0.0)
        assert np.all(y[:s] == 0.0) and np.all(y[e:] == 0.0)
    y1, _ = redact_audio(x, sr, [RedactionInterval(0.2, 0.6)], method="substitute", seed=3)
    y2, _ = redact_audio(x, sr, [RedactionInterval(0.2, 0.6)], method="substitute", seed=3)
    assert np.array_equal(y1, y2)  # 결정적


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        redact_audio(_tone(1000), 16000, [RedactionInterval(0.01, 0.02)], method="nope")


def test_length_normalized_makes_number_spans_uniform():
    sr = 16000
    x = _tone(sr)
    ivs = [
        RedactionInterval(0.20, 0.25, is_number=True, source_text="010"),
        RedactionInterval(0.50, 0.54, is_number=False, source_text="이름"),
        RedactionInterval(0.80, 0.86, is_number=True, source_text="000101-0000000"),
    ]
    y, res = redact_audio(x, sr, ivs, method="silence",
                          length_normalization={"enabled": True, "duration_s": 0.30})
    assert res.length_normalized
    # 번호 구간 두 개는 같은 길이(0.30s)로 맞춰지고, 비번호 구간은 그대로(0.04s)
    lens = [(round(iv.end - iv.start, 3), iv.is_number, iv.normalized) for iv in res.intervals]
    assert (0.30, True, True) in lens
    assert any(abs(l - 0.04) < 1e-3 and not isnum for l, isnum, _ in lens)
    # 구간 안은 0
    for iv in res.intervals:
        s, e = int(iv.start * sr), int(iv.end * sr)
        assert np.all(y[s:e] == 0.0)


def test_overlapping_intervals_merged():
    sr = 16000
    x = _tone(sr)
    ivs = [RedactionInterval(0.30, 0.50), RedactionInterval(0.40, 0.60), RedactionInterval(0.35, 0.45)]
    y, res = redact_audio(x, sr, ivs, method="silence", merge_gap_s=0.0)
    assert len(res.intervals) == 1
    assert res.intervals[0].start == pytest.approx(0.30) and res.intervals[0].end == pytest.approx(0.60)
    assert np.all(y[int(0.30 * sr):int(0.60 * sr)] == 0.0)


def test_out_of_range_intervals_clipped():
    sr = 16000
    x = _tone(sr)
    y, res = redact_audio(x, sr, [RedactionInterval(-1.0, 0.1), RedactionInterval(0.95, 5.0)], method="silence")
    assert len(y) == len(x)
    assert np.all(y[:int(0.1 * sr)] == 0.0) and np.all(y[int(0.95 * sr):] == 0.0)
