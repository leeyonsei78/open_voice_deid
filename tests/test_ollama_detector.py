import json

from voicedeid.asr import attach_char_offsets
from voicedeid.detect import DeidTargetDetector, DetectorBackendError, OllamaDetector, _merge_candidates
from voicedeid.schema import AsrResult, AsrWord, Category


def _asr(text: str) -> AsrResult:
    word = AsrWord(text, 0.0, 1.0, 0.95)
    return attach_char_offsets(AsrResult("", [word], duration=1.0))


def test_ollama_http_injection_maps_exact_substring():
    def post(url, body, timeout):
        payload = {"response": json.dumps({"items": [
            {"text": "홍길동", "category": "personal_info"},
        ]}, ensure_ascii=False)}
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")

    result = OllamaDetector(http_post=post).llm_candidates(_asr("성함은 홍길동입니다"))
    assert len(result) == 1
    assert result[0]["method"] == "ollama_llm"
    assert result[0]["confidence"] == 0.7
    assert result[0]["text"] == "홍길동"
    assert result[0]["category"] == Category.PERSONAL_INFO


def test_ollama_invalid_json_falls_back_to_rules():
    class Bad:
        def llm_candidates(self, asr):
            raise DetectorBackendError("잘못된 JSON")

    detector = DeidTargetDetector({"base_margin_s": 0.06})
    detector.llm = Bad()
    result = detector.detect(_asr("주민등록번호는 000101-0000000입니다"), duration=1.0)
    assert any(span.subtype == "rrn" for span in result.spans)
    assert detector.pop_failures()


def test_ollama_timeout_and_connection_failures_are_recorded():
    for exc in (TimeoutError("timeout"), OSError("connection refused")):
        detector = DeidTargetDetector({})
        wrapped = DetectorBackendError(str(exc))
        detector.llm = type(
            "Failing", (), {"llm_candidates": lambda self, asr, exc=wrapped: (_ for _ in ()).throw(exc)}
        )()
        result = detector.detect(_asr("보험료는 120,000원입니다"), duration=1.0)
        assert any(span.subtype == "premium" for span in result.spans)
        assert detector.pop_failures()


def test_candidate_merge_prefers_longer_then_confidence():
    merged = _merge_candidates([
        {"char_start": 0, "char_end": 3, "confidence": 0.99},
        {"char_start": 0, "char_end": 5, "confidence": 0.7},
        {"char_start": 8, "char_end": 10, "confidence": 0.5},
    ])
    assert [(x["char_start"], x["char_end"]) for x in merged] == [(0, 5), (8, 10)]
