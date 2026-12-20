"""합성음 생성 (TTS 백엔드).

백엔드
------
- mock      : 오프라인 테스트용. 글자마다 정해진 주파수의 짧은 톤(25ms)을 이어 붙여 '음성'을 만들고
              단어 경계·글자별 시각을 정확히 안다. MockAsr 가 이 톤을 다시 글자로 해독한다.
              (실제 음성이 아니며 음향적 현실성을 흉내 낸 기능 검증용 신호다.)
- edge_tts  : Microsoft Edge TTS 한국어 보이스 여러 개. WordBoundary 타임스탬프를 받아
              단어별 시각을 저장하고, 대본 글자 위치에 정렬한다. 결과는 16k mono WAV.
              (합성음이므로 개인정보가 아니다. 외부 API 는 공개·합성 자료에만 쓴다.)

결과는 16k mono float32 배열이며, `synthesize_dialogue` 가 turn 별 합성음을 이어 붙여
정답 비식별 대상 항목의 시간 위치를 채운다.
"""
from __future__ import annotations

import asyncio
import difflib
import hashlib
import io
import json
import shutil
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal

from .schema import Dialogue, SpeakerProfile

SR = 16000

# ---------------------------------------------------------------------------
# mock 음향 코덱 상수
# ---------------------------------------------------------------------------
CHIP_SAMPLES = 400          # 글자 하나 = 25 ms
CHIP_S = CHIP_SAMPLES / SR
CODE_BINS = 480
CODE_F0 = 300.0
CODE_DF = 12.0              # 300 Hz ~ 6048 Hz
CODE_AMP = 0.22
ACTIVE_RMS_THRESHOLD = 0.02

# 글자 → 두 개의 톤(주파수 2개)으로 부호화한다: 480 x 480 조합으로 한글 음절 전체를 구분
_N_HANGUL = 11172
_N_DIGITS = 10
_N_LETTERS = 26
_N_PUNCT = 4
N_SYMBOLS = _N_HANGUL + _N_DIGITS + _N_LETTERS + _N_PUNCT
B1_START = 24               # 고위 자리 bin 범위 [24, 52] (29개)
B1_COUNT = 29
B2_START = 80               # 저위 자리 bin 범위 [80, 479] (400개)
B2_COUNT = 400
_PUNCT = {",": 0, ".": 1, "?": 2, "-": 3}


class TtsBackendError(RuntimeError):
    pass


def symbol_id(ch: str) -> int | None:
    """글자 → 0 이상의 기호 번호. 공백·기호(일부)는 None (음향 칩 없음)."""
    if "가" <= ch <= "힣":
        return ord(ch) - 0xAC00
    if ch.isdigit() and ch.isascii():
        return _N_HANGUL + int(ch)
    if ch.isascii() and ch.isalpha():
        return _N_HANGUL + _N_DIGITS + (ord(ch.upper()) - ord("A"))
    if ch in _PUNCT:
        return _N_HANGUL + _N_DIGITS + _N_LETTERS + _PUNCT[ch]
    return None


def symbol_from_id(sid: int) -> str | None:
    if 0 <= sid < _N_HANGUL:
        return chr(0xAC00 + sid)
    if sid < _N_HANGUL + _N_DIGITS:
        return str(sid - _N_HANGUL)
    if sid < _N_HANGUL + _N_DIGITS + _N_LETTERS:
        return chr(ord("A") + sid - _N_HANGUL - _N_DIGITS)
    if sid < N_SYMBOLS:
        for k, v in _PUNCT.items():
            if v == sid - _N_HANGUL - _N_DIGITS - _N_LETTERS:
                return k
    return None


def symbol_bins(sid: int) -> tuple[int, int]:
    return B1_START + (sid // B2_COUNT), B2_START + (sid % B2_COUNT)


def bin_freq(b: int) -> float:
    return CODE_F0 + CODE_DF * b


def codebook() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """(주파수 배열 [CODE_BINS], 기호 번호별 (sid, b1, b2) 목록)."""
    freqs = np.array([bin_freq(b) for b in range(CODE_BINS)], dtype=np.float64)
    table = []
    for sid in range(N_SYMBOLS):
        b1, b2 = symbol_bins(sid)
        table.append((sid, b1, b2))
    return freqs, table


def char_to_chip(ch: str, amp: float = CODE_AMP) -> np.ndarray | None:
    sid = symbol_id(ch)
    if sid is None:
        return None
    b1, b2 = symbol_bins(sid)
    n = np.arange(CHIP_SAMPLES, dtype=np.float64)
    f1 = bin_freq(b1)
    f2 = bin_freq(b2)
    sig = amp * (np.sin(2.0 * np.pi * f1 * n / SR) + np.sin(2.0 * np.pi * f2 * n / SR))
    return sig.astype(np.float32)


@dataclass
class TurnAudio:
    audio: np.ndarray                 # float32 (16k mono)
    sr: int
    words: list[dict] = field(default_factory=list)       # [{text,start,end}] (turn 상대 시각)
    char_times: list[tuple[float, float]] = field(default_factory=list)  # 글자 인덱스별 (start,end)


@dataclass
class DialogueAudio:
    dialogue: Dialogue
    audio: np.ndarray
    sr: int

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sr


# ---------------------------------------------------------------------------
# TTS 백엔드
# ---------------------------------------------------------------------------
class MockTtsBackend:
    """오프라인 mock 합성음. 글자별 톤 칩 + 화자별 포먼트 색채."""

    name = "mock"

    def __init__(self, sr: int = SR, tail_silence_s: float = 0.10) -> None:
        self.sr = sr
        self.tail_silence_s = tail_silence_s
        self._filt_cache: dict[tuple[float, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def model_info(self) -> dict:
        return {
            "id": "mock-tts-tone-codec-v1",
            "revision": "1",
            "weights_sha256": None,
            "backend": "mock",
            "note": "오프라인 기능 검증용 합성 신호(실제 음성 아님)",
        }

    def _filters(self, f1: float, f2: float):
        key = (round(f1, 1), round(f2, 1))
        if key not in self._filt_cache:
            b1, a1 = signal.iirpeak(f1 / (self.sr / 2), Q=10.0)
            b2, a2 = signal.iirpeak(f2 / (self.sr / 2), Q=10.0)
            self._filt_cache[key] = (b1, a1, b2, a2)
        return self._filt_cache[key]

    def _apply_timbre(self, x: np.ndarray, prof: SpeakerProfile) -> np.ndarray:
        # 화자별 공명 두 곳(mock_f1, mock_f2)을 강하게 키워 화자 구분이 가능한 mock 음색을 만든다.
        b1, a1, b2, a2 = self._filters(prof.mock_f1 or 600.0, prof.mock_f2 or 1400.0)
        y = x + 8.0 * signal.lfilter(b1, a1, x) + 5.0 * signal.lfilter(b2, a2, x)
        return y.astype(np.float32)

    def synthesize_turn(self, text: str, profile: SpeakerProfile, turn_id: str = "") -> TurnAudio:
        chips: list[np.ndarray] = []
        char_grid = np.zeros(len(text), dtype=np.float64)   # 시작 시각(초)
        char_len = np.zeros(len(text), dtype=np.float64)    # 칩 길이(초)
        words: list[dict] = []
        n_chip = 0
        i = 0
        n = len(text)
        while i < n:
            if text[i] == " ":
                # 단어 사이: 칩 하나 길이의 무음
                chips.append(np.zeros(CHIP_SAMPLES, dtype=np.float32))
                char_grid[i] = n_chip * CHIP_S
                char_len[i] = CHIP_S
                n_chip += 1
                i += 1
                continue
            # 단어 하나
            j = i
            while j < n and text[j] != " ":
                j += 1
            w_start_s = n_chip * CHIP_S
            for k in range(i, j):
                chip = char_to_chip(text[k])
                if chip is None:
                    # 부호처럼 음향 칩이 없는 글자는 길이 0으로 시각만 기록(경계 유지)
                    char_grid[k] = n_chip * CHIP_S
                    char_len[k] = 0.0
                    continue
                chips.append(chip)
                char_grid[k] = n_chip * CHIP_S
                char_len[k] = CHIP_S
                n_chip += 1
            w_end_s = n_chip * CHIP_S
            words.append({"text": text[i:j], "start": float(w_start_s), "end": float(w_end_s)})
            i = j
        raw = np.concatenate(chips) if chips else np.zeros(0, dtype=np.float32)
        audio = self._apply_timbre(raw, profile)
        tail = int(self.tail_silence_s * self.sr)
        audio = np.concatenate([audio, np.zeros(tail, dtype=np.float32)])
        char_times = [(float(char_grid[k]), float(char_grid[k] + char_len[k])) for k in range(n)]
        return TurnAudio(audio=audio, sr=self.sr, words=words, char_times=char_times)


class EdgeTtsBackend:
    """Microsoft Edge TTS 합성음 백엔드 (WordBoundary 타임스탬프 → 글자 시각 정렬)."""

    name = "edge_tts"

    def __init__(self, cache_dir: str | Path, rate: str = "+0%", pitch: str = "+0Hz", sr: int = SR,
                 vary_by_speaker: bool = True, fallback_voices: dict[str, str] | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rate = rate
        self.pitch = pitch
        self.sr = sr
        self.vary_by_speaker = vary_by_speaker
        # Edge TTS 보이스 서비스가 일시적으로 특정 보이스 연결을 닫을 수 있다.
        # 공개·합성 자료 파일럿에서는 동일 언어·성별의 대체 보이스를 사용하되,
        # 실제 사용 보이스와 fallback은 manifest에 남긴다.
        self.fallback_voices = fallback_voices or {
            "ko-KR-HyunsuMultilingualNeural": "ko-KR-InJoonNeural",
        }
        self.used_voices: set[str] = set()
        self.fallback_events: list[dict[str, str]] = []

    def _speaker_params(self, profile: SpeakerProfile) -> tuple[str, str]:
        """한국어 보이스가 3종뿐이므로 화자 id 해시로 rate/pitch 를 미세 변형해 목소리를 조금씩 다르게 한다."""
        if not self.vary_by_speaker:
            return self.rate, self.pitch
        h = hashlib.sha256(profile.speaker_id.encode("utf-8")).digest()
        rate_pct = (h[0] % 5 - 2) * 2      # -4% .. +4%
        pitch_hz = (h[1] % 5 - 2) * 4      # -8Hz .. +8Hz
        return f"{rate_pct:+d}%", f"{pitch_hz:+d}Hz"

    def model_info(self) -> dict:
        try:
            import edge_tts  # noqa: F401
            ver = getattr(edge_tts, "__version__", "unknown")
        except Exception:  # pragma: no cover
            ver = "not-installed"
        return {
            "id": "edge-tts",
            "revision": f"edge-tts-{ver}",
            "weights_sha256": None,
            "backend": "edge_tts",
            "voices": sorted(self.used_voices),
            "fallback_events": list(self.fallback_events),
            "rate": self.rate,
            "pitch": self.pitch,
            "note": "외부 합성 TTS(공개·합성 자료에만 사용)",
        }

    def _key(self, text: str, voice: str, rate: str | None = None, pitch: str | None = None) -> str:
        payload = json.dumps({"text": text, "voice": voice, "rate": rate or self.rate,
                              "pitch": pitch or self.pitch, "v": 1}, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _decode_mp3(self, mp3: bytes) -> np.ndarray:
        if shutil.which("ffmpeg") is None:
            raise TtsBackendError("ffmpeg 가 필요합니다 (mp3 → 16k mono WAV 변환).")
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "mp3", "-i", "pipe:0",
             "-ar", str(self.sr), "-ac", "1", "-f", "wav", "pipe:1"],
            input=mp3, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if proc.returncode != 0:
            raise TtsBackendError(f"ffmpeg 변환 실패: {proc.stderr.decode('utf-8', 'ignore')[:300]}")
        with wave.open(io.BytesIO(proc.stdout), "rb") as w:
            raw = w.readframes(w.getnframes())
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return data

    async def _collect(self, text: str, voice: str, rate: str, pitch: str) -> tuple[bytes, list[dict]]:
        import edge_tts
        comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, boundary="WordBoundary")
        chunks: list[bytes] = []
        bounds: list[dict] = []
        async for ev in comm.stream():
            if ev["type"] == "audio":
                chunks.append(ev["data"])
            elif ev["type"] == "WordBoundary":
                # offset/duration 은 100ns 단위
                bounds.append({
                    "text": ev["text"],
                    "start": ev["offset"] / 1e7,
                    "end": (ev["offset"] + ev["duration"]) / 1e7,
                })
        return b"".join(chunks), bounds

    def synthesize_turn(self, text: str, profile: SpeakerProfile, turn_id: str = "") -> TurnAudio:
        rate, pitch = self._speaker_params(profile)
        requested_voice = profile.voice
        voices = [requested_voice]
        fallback = self.fallback_voices.get(requested_voice)
        if fallback and fallback not in voices:
            voices.append(fallback)
        last_error: Exception | None = None
        for voice in voices:
            key = self._key(text, voice, rate, pitch)
            wav_path = self.cache_dir / f"{key}.npy"
            json_path = self.cache_dir / f"{key}.json"
            if wav_path.exists() and json_path.exists():
                audio = np.load(wav_path).astype(np.float32)
                meta = json.loads(json_path.read_text(encoding="utf-8"))
                self.used_voices.add(meta.get("voice", voice))
                return TurnAudio(audio=audio, sr=self.sr, words=meta["words"], char_times=[tuple(x) for x in meta["char_times"]])
            try:
                mp3, bounds = asyncio.run(self._collect(text, voice, rate, pitch))
                self.used_voices.add(voice)
                if voice != requested_voice:
                    self.fallback_events.append({"requested": requested_voice, "used": voice, "turn_id": turn_id})
                break
            except Exception as e:  # 네트워크·보이스 오류를 명확히
                last_error = e
        else:
            assert last_error is not None
            raise TtsBackendError(
                f"edge-tts 합성 실패 (voice={requested_voice}): "
                f"{type(last_error).__name__}: {last_error}"
            ) from last_error
        if not mp3:
            raise TtsBackendError(f"edge-tts 가 빈 오디오를 반환했습니다 (voice={requested_voice})")
        audio = self._decode_mp3(mp3).astype(np.float32)
        char_times = align_boundaries_to_chars(text, bounds)
        words = [{"text": b["text"], "start": float(b["start"]), "end": float(b["end"])} for b in bounds]
        np.save(wav_path, audio)
        json_path.write_text(
            json.dumps(
                {"voice": voice, "rate": rate, "pitch": pitch, "words": words,
                 "char_times": [list(ct) for ct in char_times]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return TurnAudio(audio=audio, sr=self.sr, words=words, char_times=char_times)


def _norm_tok(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch.isalnum() or "가" <= ch <= "힣")


def align_boundaries_to_chars(text: str, boundaries: list[dict]) -> list[tuple[float, float]]:
    """TTS WordBoundary 목록을 대본 글자 위치별 (start,end) 시각으로 정렬한다.

    경계 단어 텍스트와 대본 텍스트를 정규화(공백·기호 제거)한 뒤 문자 단위로 대조한다.
    숫자처럼 TTS 가 다르게 읽어(예: '010'→'공일공') 일치하지 않는 구간은
    앞뒤에 맞는 글자 시각 사이를 글자 수 비례로 보간한다(프로토타입 수준, 파일럿에서 오차 확인 필요).
    """
    n = len(text)
    orig_idx = [i for i, ch in enumerate(text) if ch.isalnum() or "가" <= ch <= "힣"]
    norm_text = "".join(text[i].lower() for i in orig_idx)
    b_toks = []
    for b in boundaries:
        t = _norm_tok(b["text"])
        if t:
            b_toks.append((t, float(b["start"]), float(b["end"])))
    concat_chars: list[str] = []
    c_start: list[float] = []
    c_end: list[float] = []
    for t, s, e in b_toks:
        L = len(t)
        for j, ch in enumerate(t):
            concat_chars.append(ch)
            c_start.append(s + (e - s) * j / L)
            c_end.append(s + (e - s) * (j + 1) / L)
    concat = "".join(concat_chars)
    m = len(norm_text)
    starts: list[float | None] = [None] * m
    ends: list[float | None] = [None] * m
    sm = difflib.SequenceMatcher(None, norm_text, concat, autojunk=False)
    for blk in sm.get_matching_blocks():
        for off in range(blk.size):
            ti = blk.a + off
            ci = blk.b + off
            starts[ti] = c_start[ci]
            ends[ti] = c_end[ci]
    # 보간: 미일치 구간은 좌우 확정 시각 사이를 균등 분배
    i = 0
    while i < m:
        if starts[i] is not None:
            i += 1
            continue
        j = i
        while j < m and starts[j] is None:
            j += 1
        left_t = ends[i - 1] if i > 0 else 0.0
        right_t = starts[j] if j < m else (ends[j - 1] if j > 0 and ends[j - 1] is not None else left_t + 0.05 * (j - i))
        if right_t <= left_t:
            right_t = left_t + 0.05 * (j - i)
        step = (right_t - left_t) / (j - i)
        for k in range(i, j):
            starts[k] = left_t + step * (k - i)
            ends[k] = left_t + step * (k - i + 1)
        i = j
    # 원문 인덱스로 되돌리기(공백·기호는 이웃 값으로 채움)
    char_times: list[tuple[float, float]] = [(0.0, 0.0)] * n
    last_end = 0.0
    for k, idx in enumerate(orig_idx):
        char_times[idx] = (float(starts[k]), float(ends[k]))  # type: ignore[arg-type]
    for i in range(n):
        if char_times[i] == (0.0, 0.0) and text[i] not in " \t":
            continue
        if text[i] in " \t":
            # 공백: 직전 글자 끝 ~ 다음 글자 시작
            prev_end = last_end
            nxt = None
            for j in range(i + 1, n):
                if char_times[j] != (0.0, 0.0):
                    nxt = char_times[j][0]
                    break
            char_times[i] = (prev_end, nxt if nxt is not None else prev_end)
        last_end = char_times[i][1] if char_times[i][1] > 0 else last_end
    return char_times


# ---------------------------------------------------------------------------
# 대화 합성
# ---------------------------------------------------------------------------
def build_tts_backend(cfg: dict, root: str | Path | None = None):
    backend = (cfg or {}).get("backend", "mock")
    if backend == "mock":
        return MockTtsBackend()
    if backend == "edge_tts":
        cache = cfg.get("cache_dir", "cache/tts")
        if root is not None:
            cache = Path(root) / cache
        return EdgeTtsBackend(cache_dir=cache, rate=cfg.get("rate", "+0%"), pitch=cfg.get("pitch", "+0Hz"),
                              vary_by_speaker=bool(cfg.get("vary_by_speaker", True)),
                              fallback_voices=cfg.get("fallback_voices"))
    raise TtsBackendError(f"지원하지 않는 TTS 백엔드: {backend} (mock | edge_tts)")


def synthesize_dialogue(
    dialogue: Dialogue,
    backend,
    sr: int = SR,
    turn_gap_s: float = 0.35,
) -> DialogueAudio:
    """대화의 각 turn 을 합성해 이어 붙이고, 정답 비식별 대상 항목의 시간 위치(time_start/time_end)를 채운다."""
    parts: list[np.ndarray] = []
    offset_s = 0.0
    gap = np.zeros(int(round(turn_gap_s * sr)), dtype=np.float32)
    for turn in dialogue.turns:
        prof = dialogue.speaker(turn.speaker_id)
        ta: TurnAudio = backend.synthesize_turn(turn.text, prof, turn.turn_id)
        if ta.sr != sr:
            raise TtsBackendError(f"TTS 샘플레이트 불일치: {ta.sr} != {sr}")
        turn.start = round(offset_s, 4)
        turn.end = round(offset_s + len(ta.audio) / sr, 4)
        turn.words = [
            {"text": w["text"], "start": round(w["start"] + offset_s, 4), "end": round(w["end"] + offset_s, 4)}
            for w in ta.words
        ]
        parts.append(ta.audio.astype(np.float32))
        parts.append(gap)
        # 정답 시간 매핑
        for g in dialogue.gold:
            if g.turn_id != turn.turn_id:
                continue
            if not ta.char_times:
                raise TtsBackendError("TTS 가 글자 시각을 반환하지 않았습니다.")
            cs, ce = g.char_start, g.char_end
            if not (0 <= cs < ce <= len(ta.char_times)):
                raise ValueError(f"골드 스팬 범위 오류: {g.item_id} [{cs},{ce}) vs text len {len(ta.char_times)}")
            g.time_start = round(ta.char_times[cs][0] + offset_s, 4)
            g.time_end = round(ta.char_times[ce - 1][1] + offset_s, 4)
        offset_s += len(ta.audio) / sr + turn_gap_s
    audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    dialogue.duration = round(len(audio) / sr, 4)
    return DialogueAudio(dialogue=dialogue, audio=audio.astype(np.float32), sr=sr)


# ---------------------------------------------------------------------------
# WAV 입출력
# ---------------------------------------------------------------------------
def write_wav(path: str | Path, audio: np.ndarray, sr: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as w:
            sr = w.getframerate()
            raw = w.readframes(w.getnframes())
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return data, sr
    except (wave.Error, EOFError):
        # Zeroth-Korean OpenSLR 40 is distributed as FLAC. soundfile is
        # already a dependency of the ECAPA/SpeechBrain runtime and handles
        # both FLAC and WAV without requiring a system ffmpeg installation.
        try:
            import soundfile as sf
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("FLAC 입력에는 soundfile이 필요합니다.") from exc
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        data = np.asarray(data, dtype=np.float32).mean(axis=1)
        return data, int(sr)
