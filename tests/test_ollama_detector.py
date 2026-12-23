import json

import pytest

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


def test_ollama_model_info_records_show_and_tags_metadata():
    def post(url, body, timeout):
        assert url.endswith("/api/show")
        assert json.loads(body)["name"] == "gemma4:26b"
        return json.dumps({
            "details": {
                "parameter_size": "26.0B",
                "quantization_level": "Q4_K_M",
            },
        }).encode("utf-8")

    def get(url, timeout):
        assert url.endswith("/api/tags")
        return json.dumps({"models": [{
            "name": "gemma4:26b",
            "digest": "sha256:test-digest",
            "details": {
                "parameter_size": "26.0B",
                "quantization_level": "Q4_K_M",
            },
        }]}).encode("utf-8")

    info = OllamaDetector(
        model="gemma4:26b", http_post=post, http_get=get,
    ).model_info()
    assert info["digest"] == "sha256:test-digest"
    assert info["parameter_size"] == "26.0B"
    assert info["quantization_level"] == "Q4_K_M"
    assert info["metadata_error"] is None


def test_ollama_model_info_failure_is_nonfatal_and_explained():
    def post(url, body, timeout):
        raise OSError("connection refused")

    def get(url, timeout):
        raise OSError("connection refused")

    info = OllamaDetector(http_post=post, http_get=get).model_info()
    assert info["digest"] is None
    assert info["parameter_size"] is None
    assert info["quantization_level"] is None
    assert "connection refused" in info["metadata_error"]


def test_ollama_request_options_and_call_telemetry():
    captured = {}

    def post(url, body, timeout):
        captured.update(url=url, body=json.loads(body), timeout=timeout)
        payload = {"response": json.dumps({"items": [
            {"text": "홍길동", "category": "personal_info"},
            {"text": "없는 후보", "category": "personal_info"},
        ]}, ensure_ascii=False)}
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")

    detector = OllamaDetector(
        model="gemma4:26b",
        think=False,
        num_ctx=8192,
        num_predict=2048,
        timeout_s=300,
        http_post=post,
    )
    result = detector.llm_candidates(_asr("성함은 홍길동입니다"))

    assert len(result) == 1
    assert captured["url"].endswith("/api/generate")
    assert captured["timeout"] == 300
    assert captured["body"]["model"] == "gemma4:26b"
    assert captured["body"]["think"] is False
    assert captured["body"]["options"] == {"num_ctx": 8192, "num_predict": 2048}
    assert captured["body"]["format"] == {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "category": {
                            "type": "string",
                            "enum": ["personal_info", "unique_id", "credit_info", "medical"],
                        },
                    },
                    "required": ["text", "category"],
                },
            },
        },
        "required": ["items"],
    }
    assert '{"items":[' in captured["body"]["prompt"]
    assert "홍길동" in captured["body"]["prompt"]
    assert "010-1234-5678" in captured["body"]["prompt"]
    assert "당뇨병" in captured["body"]["prompt"]
    stats = detector.pop_call_stats()
    assert len(stats) == 1
    assert stats[0]["failure"] is False
    assert stats[0]["unlocated_candidates"] == 1
    assert stats[0]["located_candidates"] == 1
    assert stats[0]["response_preview"] == '{"items": [{"text": "홍길동", "category": "personal_info"}, {"text": "없는 후보", "category": "personal_info"}]}'
    assert stats[0]["empty_kind"] is None
    assert stats[0]["duration_s"] >= 0
    assert stats[0]["request_sha256"]
    assert stats[0]["response_sha256"]
    assert stats[0]["timed_out"] is False
    assert stats[0]["thinking_response"] is False


def test_ollama_draft_num_predict_zero_is_sent_as_an_option():
    captured = {}

    def post(url, body, timeout):
        captured.update(url=url, body=json.loads(body), timeout=timeout)
        return json.dumps({
            "response": json.dumps({"items": []}),
        }).encode("utf-8")

    detector = OllamaDetector(
        think=False,
        num_ctx=8192,
        num_predict=2048,
        draft_num_predict=0,
        http_post=post,
    )
    detector.llm_candidates(_asr("개인정보가 없습니다"))

    assert captured["body"]["think"] is False
    assert captured["body"]["options"]["num_ctx"] == 8192
    assert captured["body"]["options"]["num_predict"] == 2048
    assert captured["body"]["options"]["draft_num_predict"] == 0


def test_ollama_whitespace_insensitive_candidate_mapping():
    def post(url, body, timeout):
        return json.dumps({"response": json.dumps({"items": [
            {"text": "010 1234 5678", "category": "personal_info"},
        ]}, ensure_ascii=False)}, ensure_ascii=False).encode("utf-8")

    detector = OllamaDetector(http_post=post)
    result = detector.llm_candidates(_asr("연락처는 010  1234 5678입니다"))
    assert len(result) == 1
    assert result[0]["char_start"] == 5
    assert result[0]["char_end"] == 19
    stats = detector.pop_call_stats()[0]
    assert stats["located_candidates"] == 1
    assert stats["unlocated_candidates"] == 0


def test_ollama_empty_response_kinds_are_recorded():
    def post(url, body, timeout):
        return json.dumps({"response": "[]"}).encode("utf-8")

    detector = OllamaDetector(http_post=post)
    assert detector.llm_candidates(_asr("개인정보가 없습니다")) == []
    stats = detector.pop_call_stats()
    assert stats[0]["empty_kind"] == "items_empty"
    assert stats[0]["failure"] is False

    def blank_post(url, body, timeout):
        return json.dumps({"response": ""}).encode("utf-8")

    detector = OllamaDetector(http_post=blank_post)
    assert detector.llm_candidates(_asr("개인정보가 없습니다")) == []
    stats = detector.pop_call_stats()
    assert stats[0]["empty_kind"] == "response_empty"


def test_ollama_failure_telemetry_keeps_reason():
    def post(url, body, timeout):
        raise OSError("connection refused")

    detector = OllamaDetector(http_post=post)
    with pytest.raises(DetectorBackendError):
        detector.llm_candidates(_asr("보험료는 120,000원입니다"))
    stats = detector.pop_call_stats()
    assert stats[0]["failure"] is True
    assert "connection refused" in stats[0]["failure_reason"]
    assert stats[0]["response_preview"] == ""


def test_deid_detector_passes_llm_options():
    detector = DeidTargetDetector({
        "llm": {
            "enabled": True,
            "model": "gemma4:26b",
            "think": False,
            "num_ctx": 8192,
            "num_predict": 2048,
            "draft_num_predict": 0,
            "temperature": 0,
            "top_p": 1,
            "seed": 20261218,
            "keep_alive": -1,
            "timeout_s": 300,
        },
    })
    assert detector.llm.model == "gemma4:26b"
    assert detector.llm.think is False
    assert detector.llm.num_ctx == 8192
    assert detector.llm.num_predict == 2048
    assert detector.llm.draft_num_predict == 0
    assert detector.llm.temperature == 0
    assert detector.llm.top_p == 1
    assert detector.llm.seed == 20261218
    assert detector.llm.keep_alive == -1
    assert detector.llm.timeout_s == 300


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
