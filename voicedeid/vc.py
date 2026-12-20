"""목소리 변환(화자 익명화) — 공개 모델/알고리즘만 사용, 새 변환 모델을 학습하지 않는다.

구현
----
- `NoAnonymizer`        : 변환하지 않음(A, C, S 조건)
- `McAdamsAnonymizer`   : LPC 계수 a_k → a_k * α^k 로 스펙트럼 포락선을 워핑하는 McAdams 계수 기반 DSP 변환.
                          순수 numpy/scipy 독자 구현이다. (VPC 2026 베이스라인 B2 와 같은 계열의 공개 알고리즘이지만
                          GPL 코드는 복사하지 않았다.)
                          `per_utterance_jitter` > 0 이면 구간(발화)마다 α 를 무작위로 달리해
                          발화 간 화자 연결(linkability)을 끊는다(랜덤 VTLN, kNN-VC 의 임의 화자 선택을 단순화한 것).
- `KnnVcAdapter`, `FreeVcAdapter` : 추후 어댑터 자리(프로토콜만 정의, 미구현).

원본 길이를 보존한다. 입력/출력: float32 1채널 16k.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np
from scipy import signal


class Anonymizer(Protocol):
    name: str

    def process(
        self,
        audio: np.ndarray,
        sr: int,
        rng: np.random.Generator | None = None,
        segment_bounds: Sequence[tuple[float, float]] | None = None,
    ) -> np.ndarray: ...

    def model_info(self) -> dict: ...


class VcBackendError(RuntimeError):
    pass


class NoAnonymizer:
    name = "none"

    def process(self, audio, sr, rng=None, segment_bounds=None) -> np.ndarray:
        return np.array(audio, dtype=np.float32, copy=True)

    def model_info(self) -> dict:
        return {"id": "none", "revision": "0", "weights_sha256": None, "backend": "none"}


# ---------------------------------------------------------------------------
# LPC 유틸 (순수 구현)
# ---------------------------------------------------------------------------
def levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """자기상관 r[0..order] 로 예측계수 a[0..order] (a[0]=1, x[n]+Σa_k x[n-k]=e[n]) 를 구한다."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = float(r[0])
    if e <= 1e-12:
        return a
    for i in range(1, order + 1):
        acc = float(r[i]) + float(np.dot(a[1:i], r[i - 1:0:-1])) if i > 1 else float(r[i])
        k = -acc / e
        a_new = a.copy()
        if i > 1:
            a_new[1:i] = a[1:i] + k * a[i - 1:0:-1]
        a_new[i] = k
        a = a_new
        e *= (1.0 - k * k)
        if e <= 1e-12:
            break
    return a


class McAdamsAnonymizer:
    """McAdams 계수 워핑 (프레임별 LPC 잔차 합성 + OLA)."""

    def __init__(
        self,
        alpha: float = 0.90,
        lpc_order: int = 16,
        frame_len: int = 512,
        hop_len: int = 128,
        per_utterance_jitter: float = 0.0,
        alpha_min: float = 0.55,
        alpha_max: float = 0.97,
        preemphasis: float = 0.0,
    ) -> None:
        self.alpha = float(alpha)
        self.lpc_order = int(lpc_order)
        self.frame_len = int(frame_len)
        self.hop_len = int(hop_len)
        self.per_utterance_jitter = float(per_utterance_jitter)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.preemphasis = float(preemphasis)
        self.name = "mcadams"
        if not (0.0 < self.alpha_max < 1.0) or not (0.0 < self.alpha_min < 1.0):
            raise ValueError("alpha 는 0과 1 사이여야 합니다.")

    def model_info(self) -> dict:
        return {
            "id": "mcadams-lpc-warp-v1",
            "revision": "1",
            "weights_sha256": None,  # 학습 가중치 없는 결정적 신호처리
            "backend": "mcadams",
            "params": {
                "alpha": self.alpha,
                "lpc_order": self.lpc_order,
                "frame_len": self.frame_len,
                "hop_len": self.hop_len,
                "per_utterance_jitter": self.per_utterance_jitter,
                "alpha_min": self.alpha_min,
                "alpha_max": self.alpha_max,
            },
        }

    def _sample_alpha(self, rng: np.random.Generator | None) -> float:
        if self.per_utterance_jitter <= 0:
            return self.alpha
        r = rng if rng is not None else np.random.default_rng(0)
        a = self.alpha + float(r.uniform(-self.per_utterance_jitter, self.per_utterance_jitter))
        return float(np.clip(a, self.alpha_min, self.alpha_max))

    def _warp_segment(self, x: np.ndarray, alpha: float) -> np.ndarray:
        n = len(x)
        if n == 0:
            return x
        if self.preemphasis > 0:
            xin = signal.lfilter([1.0, -self.preemphasis], [1.0], x).astype(np.float32)
        else:
            xin = x
        frame = self.frame_len
        hop = self.hop_len
        w = signal.windows.hann(frame, sym=False).astype(np.float64)
        order = self.lpc_order
        k = np.arange(order + 1, dtype=np.float64)
        warp = alpha ** k
        pad = frame
        xp = np.concatenate([np.zeros(pad, dtype=np.float32), xin, np.zeros(pad + frame, dtype=np.float32)])
        out_buf = np.zeros(len(xp), dtype=np.float64)
        norm_buf = np.zeros(len(xp), dtype=np.float64)
        n_frames = max(1, (len(xp) - frame) // hop + 1)
        for fi in range(n_frames):
            s = fi * hop
            seg = xp[s:s + frame].astype(np.float64)
            if seg.size < frame:
                break
            xw = seg * w
            # 자기상관
            r = np.empty(order + 1, dtype=np.float64)
            for lag in range(order + 1):
                r[lag] = float(np.dot(xw[:frame - lag], xw[lag:]))
            if r[0] < 1e-9:
                continue
            r[0] *= 1.001
            a = levinson_durbin(r, order)
            e = signal.lfilter(a, [1.0], xw)
            b = a * warp
            yw = signal.lfilter([1.0], b, e)
            if not np.all(np.isfinite(yw)):
                continue
            out_buf[s:s + frame] += yw * w
            norm_buf[s:s + frame] += w * w
        norm_buf = np.where(norm_buf > 1e-6, norm_buf, 1.0)
        y = (out_buf / norm_buf)[pad: pad + n]
        if self.preemphasis > 0:
            y = signal.lfilter([1.0], [1.0, -self.preemphasis], y)
        # LPC synthesis can reduce the energy substantially for some real
        # speech frames. Preserve the input RMS so the transformed voice is
        # not mistaken for silence by downstream VAD/embedding extraction.
        input_rms = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))
        output_rms = float(np.sqrt(np.mean(np.asarray(y, dtype=np.float64) ** 2)))
        if input_rms > 1e-8 and output_rms > 1e-8:
            y = y * (input_rms / output_rms)
        return y.astype(np.float32)

    def process(self, audio, sr, rng=None, segment_bounds=None) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        y = np.array(x, dtype=np.float32, copy=True)
        if segment_bounds:
            for (t0, t1) in segment_bounds:
                s = max(0, int(round(t0 * sr)))
                e = min(len(y), int(round(t1 * sr)))
                if e - s < 16:
                    continue
                a = self._sample_alpha(rng)
                y[s:e] = self._warp_segment(x[s:e], a)
            return y
        a = self._sample_alpha(rng)
        return self._warp_segment(x, a)


# ---------------------------------------------------------------------------
# mock 코드 호환 변조 (mock 실행 전용)
# ---------------------------------------------------------------------------
def peaking_biquad(f0: float, gain_db: float, q: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """RBJ cookbook 피킹 EQ 바이쿼드."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * max(20.0, min(f0, sr / 2 - 100.0)) / sr
    alpha = np.sin(w0) / (2.0 * max(0.1, q))
    b = np.array([1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A])
    return b / a[0], a / a[0]


class MockVcAnonymizer:
    """mock 실행 전용 화자 변조(대리): 구간(발화)마다 무작위 피킹 EQ 로 스펙트럼 봉투를 바꾼다.

    목적: mock 톤 코덱(MockTts/MockAsr)이 해독 가능한 상태로 화자 음색만 무작위로 바꿔
    L1/탐지 파이프라인과 S1(EER) 흐름을 비퇴화적으로 검증한다.
    실제 음성 파일럿에서는 `McAdamsAnonymizer`(또는 추후 kNN-VC/FreeVC)를 쓴다.
    """

    name = "mock_vc"

    def __init__(
        self,
        n_peaks: int = 3,
        gain_db_range: tuple[float, float] = (3.0, 7.0),
        q_range: tuple[float, float] = (0.8, 1.6),
        f_range: tuple[float, float] = (350.0, 4800.0),
        gain_range: tuple[float, float] = (0.85, 1.15),
    ) -> None:
        self.n_peaks = int(n_peaks)
        self.gain_db_range = gain_db_range
        self.q_range = q_range
        self.f_range = f_range
        self.gain_range = gain_range

    def model_info(self) -> dict:
        return {
            "id": "mock-vc-rand-eq-v1",
            "revision": "1",
            "weights_sha256": None,
            "backend": "mock_vc",
            "params": {
                "n_peaks": self.n_peaks, "gain_db_range": list(self.gain_db_range),
                "q_range": list(self.q_range), "f_range": list(self.f_range),
                "note": "mock 톤 코덱과 호환되는 대리 변조(실제 음성용 아님)",
            },
        }

    def _one(self, x: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
        y = np.asarray(x, dtype=np.float64)
        for _ in range(self.n_peaks):
            f0 = float(rng.uniform(*self.f_range))
            g = float(rng.uniform(*self.gain_db_range))
            if rng.random() < 0.5:
                g = -g
            q = float(rng.uniform(*self.q_range))
            b, a = peaking_biquad(f0, g, q, sr)
            y = signal.lfilter(b, a, y)
        g = float(rng.uniform(*self.gain_range))
        n = len(y)
        nf = min(80, max(1, n // 4))
        if n > 2 * nf:
            env = np.ones(n)
            env[:nf] = np.linspace(0.0, 1.0, nf)
            env[-nf:] = np.linspace(1.0, 0.0, nf)
            y = y * env
        return (y * g).astype(np.float32)

    def process(self, audio, sr, rng=None, segment_bounds=None) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        y = np.array(x, dtype=np.float32, copy=True)
        r = rng if rng is not None else np.random.default_rng(0)
        if segment_bounds:
            for (t0, t1) in segment_bounds:
                s = max(0, int(round(t0 * sr)))
                e = min(len(y), int(round(t1 * sr)))
                if e - s < 16:
                    continue
                y[s:e] = self._one(x[s:e], sr, r)
            return y
        return self._one(x, sr, r)


class _ExternalVcAdapter:
    """공개 VC 런타임을 주입하는 길이 보존 어댑터 공통부.

    kNN-VC/FreeVC 프로젝트마다 Python API와 checkpoint 배포 방식이 달라
    GPL 코드를 복사하지 않고 callable 경계를 둔다. 실제 런타임은
    ``processor(audio, sr, reference=...)`` 형태로 주입하며, 주입되지 않은
    환경에서는 모호한 fallback 대신 명확히 실패한다.
    """

    backend = "external_vc"
    model_id = "external-vc"
    license = "MIT"

    def __init__(
        self,
        *,
        processor: Callable | None = None,
        weights_path: str | Path | None = None,
        weights_sha256: str | None = None,
        revision: str | None = None,
        reference_pool: Sequence[Any] | None = None,
    ) -> None:
        self.processor = processor
        self.weights_path = Path(weights_path) if weights_path else None
        self.expected_sha256 = weights_sha256
        self.revision = revision or "unconfigured"
        self.reference_pool = list(reference_pool or [])
        self.last_meta: dict = {}
        if self.weights_path is not None and not self.weights_path.is_file():
            raise VcBackendError(f"{self.name} 가중치 파일이 없습니다: {self.weights_path}")
        if self.weights_path is not None and self.expected_sha256:
            digest = hashlib.sha256(self.weights_path.read_bytes()).hexdigest()
            if digest != self.expected_sha256:
                raise VcBackendError(
                    f"{self.name} 가중치 SHA-256 불일치: expected={self.expected_sha256} actual={digest}"
                )
            self.actual_sha256 = digest
        elif self.weights_path is not None:
            self.actual_sha256 = hashlib.sha256(self.weights_path.read_bytes()).hexdigest()
        else:
            self.actual_sha256 = None

    def model_info(self) -> dict:
        return {
            "id": self.model_id,
            "revision": self.revision,
            "weights_sha256": self.actual_sha256,
            "backend": self.backend,
            "license": self.license,
            "reference_pool_size": len(self.reference_pool),
            "last_meta": dict(self.last_meta),
            "note": "공개 MIT VC 런타임 callable 주입 방식; 한국어 성능은 별도 파일럿 확인 필요",
        }

    def _call_processor(self, audio: np.ndarray, sr: int, reference: Any) -> tuple[np.ndarray, int]:
        if self.processor is None:
            raise VcBackendError(
                f"{self.name} 런타임이 설치·주입되지 않았습니다. "
                "공개 MIT kNN-VC/FreeVC runtime과 가중치를 준비한 뒤 processor를 연결하세요."
            )
        try:
            result = self.processor(audio, sr, reference=reference)
        except TypeError:
            result = self.processor(audio, sr)
        if isinstance(result, tuple) and len(result) == 2:
            output, output_sr = result
        else:
            output, output_sr = result, sr
        return np.asarray(output, dtype=np.float32).reshape(-1), int(output_sr)

    def _preserve_length(self, output: np.ndarray, output_sr: int, sr: int, target_len: int) -> np.ndarray:
        y = output
        resampled = False
        if output_sr != sr and len(y):
            from scipy import signal

            y = signal.resample(y, max(1, round(len(y) * sr / output_sr))).astype(np.float32)
            resampled = True
        before = len(y)
        if len(y) > target_len:
            y = y[:target_len]
        elif len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        self.last_meta = {
            "input_samples": int(target_len),
            "output_samples_before_normalize": int(before),
            "output_samples": int(len(y)),
            "output_sr": int(output_sr),
            "target_sr": int(sr),
            "resampled": resampled,
            "trimmed_samples": max(0, before - target_len),
            "padded_samples": max(0, target_len - before),
        }
        return np.asarray(y, dtype=np.float32)

    def process(self, audio, sr, rng=None, segment_bounds=None) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        r = rng if rng is not None else np.random.default_rng(0)
        reference = None
        if self.reference_pool:
            reference = self.reference_pool[int(r.integers(0, len(self.reference_pool)))]
        y, output_sr = self._call_processor(x, sr, reference)
        return self._preserve_length(y, output_sr, sr, len(x))


class KnnVcAdapter(_ExternalVcAdapter):
    """kNN-VC(MIT) 공개 runtime을 연결하는 adapter.

    WavLM-large의 라이선스가 확인되지 않은 배포물은 자동 다운로드하지
    않으며, callable·checkpoint·SHA-256을 명시적으로 주입해야 한다.
    """

    name = "knn_vc"
    backend = "knn_vc"
    model_id = "bshall/knn-vc"


class FreeVcAdapter(_ExternalVcAdapter):
    """FreeVC(MIT) 공개 runtime을 연결하는 길이 보존 adapter."""

    name = "free_vc"
    backend = "freevc"
    model_id = "OlaWod/FreeVC"


def build_anonymizer(cfg: dict | None):
    cfg = cfg or {}
    backend = cfg.get("backend", "mcadams")
    if backend in ("none", "noop"):
        return NoAnonymizer()
    if backend == "mock":
        return MockVcAnonymizer(
            n_peaks=cfg.get("n_peaks", 3),
            gain_db_range=tuple(cfg.get("gain_db_range", (3.0, 7.0))),
            q_range=tuple(cfg.get("q_range", (0.8, 1.6))),
            f_range=tuple(cfg.get("f_range", (350.0, 4800.0))),
        )
    if backend in ("mcadams", "mcadams_dsp"):
        return McAdamsAnonymizer(
            alpha=cfg.get("alpha", 0.90),
            lpc_order=cfg.get("lpc_order", 16),
            frame_len=cfg.get("frame_len", 512),
            hop_len=cfg.get("hop_len", 128),
            per_utterance_jitter=cfg.get("per_utterance_jitter", 0.0),
            alpha_min=cfg.get("alpha_min", 0.55),
            alpha_max=cfg.get("alpha_max", 0.97),
        )
    if backend == "knn_vc":
        return KnnVcAdapter(
            processor=cfg.get("processor"),
            weights_path=cfg.get("weights_path"),
            weights_sha256=cfg.get("weights_sha256"),
            revision=cfg.get("revision"),
            reference_pool=cfg.get("reference_pool"),
        )
    if backend == "freevc":
        return FreeVcAdapter(
            processor=cfg.get("processor"),
            weights_path=cfg.get("weights_path"),
            weights_sha256=cfg.get("weights_sha256"),
            revision=cfg.get("revision"),
            reference_pool=cfg.get("reference_pool"),
        )
    raise ValueError(f"지원하지 않는 목소리 변환 백엔드: {backend} (none | mcadams | knn_vc | freevc)")
