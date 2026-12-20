from voicedeid.schema import Dialogue, SpeakerProfile, Turn
from voicedeid.run_experiment import _limit_zeroth_by_speaker


def _dialogue(speaker_id: str, index: int) -> Dialogue:
    return Dialogue(
        dialogue_id=f"{speaker_id}_{index}",
        template_id="zeroth_korean",
        consultation_type="zeroth_korean",
        split="test",
        seed=index,
        speakers=[SpeakerProfile(speaker_id, "customer", "U", "unknown", "zeroth-korean")],
        turns=[Turn(f"{speaker_id}_{index}_t00", 0, speaker_id, "customer", "문장")],
        gold=[],
        fictional=False,
    )


def test_zeroth_limit_keeps_all_utts_for_selected_speakers():
    all_dialogues = [
        _dialogue("zeroth_001", 0), _dialogue("zeroth_001", 1),
        _dialogue("zeroth_002", 0), _dialogue("zeroth_002", 1),
        _dialogue("zeroth_003", 0), _dialogue("zeroth_003", 1),
    ]
    limited = _limit_zeroth_by_speaker(all_dialogues, 2)
    assert len(limited) == 4
    assert {d.speakers[0].speaker_id for d in limited} == {"zeroth_001", "zeroth_002"}
