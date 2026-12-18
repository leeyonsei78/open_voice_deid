import numpy as np

from voicedeid.asr import MockAsr
from voicedeid.tts import (
    MockTtsBackend,
    align_boundaries_to_chars,
    synthesize_dialogue,
    write_wav,
    read_wav,
)


def test_mock_tts_deterministic():
    prof_a = __import__("voicedeid.scripts_gen", fromlist=["generate_split"]).generate_split("test", 1, 1)[0].speakers[0]
    tts = MockTtsBackend()
    a = tts.synthesize_turn("보험료는 십이만 원이에요.", prof_a)
    b = tts.synthesize_turn("보험료는 십이만 원이에요.", prof_a)
    assert np.array_equal(a.audio, b.audio)
    assert [w["text"] for w in a.words] == ["보험료는", "십이만", "원이에요."]
    assert len(a.char_times) == len("보험료는 십이만 원이에요.")
    # 글자 시각이 단조 증가
    starts = [ct[0] for ct in a.char_times if ct[1] > ct[0]]
    assert starts == sorted(starts)


def test_mock_asr_clean_roundtrip(small_test_dialogue, small_test_audio, clean_asr):
    audio, sr = small_test_audio
    res = clean_asr.transcribe(audio, sr)
    ref = " ".join(t.text for t in small_test_dialogue.turns)
    assert res.text == ref
    # 단어별 글자 위치가 text 와 정합
    for w in res.words:
        assert res.text[w.char_start:w.char_end] == w.word


def test_mock_asr_deterministic_and_salt_differs(small_test_audio):
    audio, _ = small_test_audio
    a1 = MockAsr(name="p", seed_salt="s1", char_sub_rate=0.05, time_jitter_s=0.05)
    a2 = MockAsr(name="p", seed_salt="s1", char_sub_rate=0.05, time_jitter_s=0.05)
    b1 = MockAsr(name="p", seed_salt="s2", char_sub_rate=0.05, time_jitter_s=0.05)
    t1 = a1.transcribe(audio).text
    t2 = a2.transcribe(audio).text
    t3 = b1.transcribe(audio).text
    assert t1 == t2
    assert t1 != t3


def test_mock_asr_empty_audio():
    asr = MockAsr(name="clean", char_sub_rate=0, char_del_rate=0, char_ins_rate=0, time_jitter_s=0)
    res = asr.transcribe(np.zeros(16000, dtype=np.float32))
    assert res.text == "" and res.words == []


def test_align_boundaries_to_chars_matches_and_interpolates():
    text = "보험료는 120,000원입니다."
    boundaries = [
        {"text": "보험료는", "start": 0.0, "end": 0.5},
        {"text": "원입니다", "start": 1.2, "end": 1.8},
    ]
    ct = align_boundaries_to_chars(text, boundaries)
    assert len(ct) == len(text)
    # 숫자 구간은 보간되어 단조 증가
    num_times = [ct[i] for i, ch in enumerate(text) if ch.isdigit()]
    assert all(0.5 <= s <= 1.2 for s, e in num_times)
    assert all(num_times[i][0] <= num_times[i + 1][0] for i in range(len(num_times) - 1))
    # 첫 글자는 경계 시각과 일치
    assert ct[0][0] == 0.0 and ct[3][1] == 0.5


def test_wav_io_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    x = (0.2 * rng.standard_normal(1600)).astype(np.float32)
    p = tmp_path / "x.wav"
    write_wav(p, x, 16000)
    y, sr = read_wav(p)
    assert sr == 16000 and len(y) == len(x)
    assert np.max(np.abs(x - y)) < 1e-3
