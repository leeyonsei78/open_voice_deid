import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voicedeid.scripts_gen import generate_split  # noqa: E402
from voicedeid.tts import MockTtsBackend, synthesize_dialogue  # noqa: E402


@pytest.fixture(scope="session")
def small_test_dialogue():
    """test split 첫 대화 (mock 합성음 아님; 합성은 아래 픽스처)."""
    return generate_split("test", 1, 20261218)[0]


@pytest.fixture(scope="session")
def small_test_audio(small_test_dialogue):
    da = synthesize_dialogue(small_test_dialogue, MockTtsBackend())
    return da.audio, da.sr


@pytest.fixture(scope="session")
def clean_asr():
    from voicedeid.asr import MockAsr
    return MockAsr(name="clean", char_sub_rate=0.0, char_del_rate=0.0, char_ins_rate=0.0, time_jitter_s=0.0)
