"""비식별 대상 구간 제거(redaction).

오디오는 WAV 16k mono float32, 길이를 보존한다.
- 방법: `silence`(묵음) / `beep`(1kHz 삐 소리) / `substitute`(합성음 대체)
- 겹침/인접 구간 병합
- `length_normalized` 모드: 번호류 제거 구간을 균일 길이(duration_s)로 맞춘다
  (번호 자릿수·길이에서 정보가 새는 것을 막기 위한 조건).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from .schema import RedactionInterval, RedactionResult

METHODS = ("silence", "beep", "substitute")
BEEP_FREQ = 1000.0


def merge_intervals(intervals: Iterable[tuple[float, float]], gap_s: float = 0.0) -> list[tuple[float, float]]:
    """겹치거나 gap_s 이내로 붙은 구간을 병합한다."""
    items = sorted((float(s), float(e)) for s, e in intervals if e > s)
    merged: list[list[float]] = []
    for s, e in items:
        if merged and s <= merged[-1][1] + gap_s:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(a, b) for a, b in merged]


def merge_redaction_intervals(intervals: list[RedactionInterval], gap_s: float = 0.0) -> list[RedactionInterval]:
    items = sorted((iv for iv in intervals if iv.end > iv.start), key=lambda x: (x.start, x.end))
    out: list[RedactionInterval] = []
    for iv in items:
        if out and iv.start <= out[-1].end + gap_s:
            last = out[-1]
            last.end = max(last.end, iv.end)
            last.normalized = last.normalized and iv.normalized
            last.is_number = last.is_number and iv.is_number
            if iv.source_text and iv.source_text not in last.source_text:
                last.source_text = (last.source_text + " " + iv.source_text).strip()
        else:
            out.append(
                RedactionInterval(
                    start=iv.start, end=iv.end, method=iv.method, kind=iv.kind,
                    normalized=iv.normalized, is_number=iv.is_number,
                    source_text=iv.source_text, category=iv.category,
                )
            )
    return out


def normalize_lengths(
    intervals: list[RedactionInterval],
    duration_s: float,
    audio_duration: float,
) -> list[RedactionInterval]:
    """번호류(is_number) 구간을 가운데 정렬해 균일 길이 duration_s 로 늘리거나 줄인다."""
    out: list[RedactionInterval] = []
    for iv in intervals:
        if not iv.is_number:
            out.append(iv)
            continue
        orig = iv.end - iv.start
        target = max(duration_s, orig)
        if abs(target - orig) < 1e-9:
            out.append(RedactionInterval(iv.start, iv.end, iv.method, iv.kind, True, iv.is_number, iv.source_text, iv.category))
            continue
        mid = 0.5 * (iv.start + iv.end)
        s = mid - target / 2.0
        e = mid + target / 2.0
        if s < 0:
            s, e = 0.0, e - s
        if audio_duration > 0 and e > audio_duration:
            e = audio_duration
            s = max(0.0, e - target)
        out.append(RedactionInterval(round(s, 4), round(e, 4), iv.method, iv.kind, True, True, iv.source_text, iv.category))
    return out


def _fade(n_fade: int, n: int) -> np.ndarray:
    env = np.ones(n, dtype=np.float32)
    if n_fade > 0 and n > 2 * n_fade:
        ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
        env[:n_fade] = ramp
        env[-n_fade:] = ramp[::-1]
    return env


def _make_beep(n: int, sr: int, fade_ms: float) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sr
    sig = 0.25 * np.sin(2.0 * np.pi * BEEP_FREQ * t)
    n_fade = int(fade_ms * sr / 1000.0)
    return (sig * _fade(n_fade, n)).astype(np.float32)


def _make_substitute(n: int, sr: int, seed: int, fade_ms: float) -> np.ndarray:
    """합성 '대체음': 결정적 의사 음성(변조된 다중 톤 + 약한 잡음)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / sr
    f0 = 420.0 + 180.0 * rng.random()
    f1 = 900.0 + 300.0 * rng.random()
    sweep = 1.0 + 0.15 * np.sin(2.0 * np.pi * 2.5 * t + rng.random() * 6.28)
    phase0 = 2.0 * np.pi * np.cumsum(f0 * sweep) / sr
    phase1 = 2.0 * np.pi * np.cumsum(f1 * sweep) / sr
    am = 0.6 + 0.4 * np.sin(2.0 * np.pi * 4.0 * t + rng.random() * 6.28)
    sig = 0.14 * am * np.sin(phase0) + 0.07 * am * np.sin(phase1) + 0.015 * rng.standard_normal(n)
    n_fade = int(fade_ms * sr / 1000.0)
    return (sig * _fade(n_fade, n)).astype(np.float32)


def redact_audio(
    audio: np.ndarray,
    sr: int,
    intervals: list[RedactionInterval],
    method: str = "silence",
    fade_ms: float = 5.0,
    merge_gap_s: float = 0.02,
    length_normalization: dict | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, RedactionResult]:
    """구간을 제거(대체)한 새 오디오와 RedactionResult 를 돌려준다. 원본 배열은 바꾸지 않는다."""
    if method not in METHODS:
        raise ValueError(f"지원하지 않는 제거 방법: {method} (가능: {METHODS})")
    y = np.array(audio, dtype=np.float32, copy=True)
    duration = len(y) / sr
    ivs = [
        RedactionInterval(
            start=max(0.0, float(iv.start)), end=min(duration, float(iv.end)),
            method=method, kind=iv.kind, normalized=iv.normalized, is_number=iv.is_number,
            source_text=iv.source_text, category=iv.category,
        )
        for iv in intervals
    ]
    ivs = [iv for iv in ivs if iv.end > iv.start]
    ln = length_normalization or {}
    normalized_applied = False
    if ln.get("enabled"):
        ivs = normalize_lengths(ivs, float(ln.get("duration_s", 1.2)), duration)
        normalized_applied = True
    ivs = merge_redaction_intervals(ivs, gap_s=merge_gap_s)

    for iv in ivs:
        s = int(round(max(0.0, iv.start) * sr))
        e = int(round(min(duration, iv.end) * sr))
        s = max(0, min(s, len(y)))
        e = max(s, min(e, len(y)))
        n = e - s
        if n <= 0:
            continue
        if method == "silence":
            y[s:e] = 0.0
        elif method == "beep":
            y[s:e] = _make_beep(n, sr, fade_ms)
        else:
            y[s:e] = _make_substitute(n, sr, seed + s, fade_ms)

    result = RedactionResult(
        intervals=ivs,
        method=method,
        length_normalized=bool(ln.get("enabled", False)),
        audio_duration=round(duration, 4),
        meta={"fade_ms": fade_ms, "merge_gap_s": merge_gap_s, "normalized_applied": normalized_applied},
    )
    return y, result
