"""Tests for tool-call log status detection."""

import json

from aria.tools.decorators import _result_status


def test_success_envelope_is_success():
    status, detail = _result_status(json.dumps({"status": "success", "data": {}}))
    assert status == "success"
    assert detail == ""


def test_standard_error_envelope_is_error():
    payload = {
        "status": "error",
        "data": {"error": {"code": "INVALID_ARGS", "message": "bad args"}},
    }
    status, detail = _result_status(json.dumps(payload))
    assert status == "error"
    assert 'error_code="INVALID_ARGS"' in detail
    assert "bad args" in detail


def test_legacy_top_level_error_is_error():
    payload = {
        "status": "error",
        "error": {"code": "TYPEERROR", "message": "missing argument"},
    }
    status, detail = _result_status(json.dumps(payload))
    assert status == "error"
    assert 'error_code="TYPEERROR"' in detail


def test_plain_text_is_success():
    status, detail = _result_status("not json")
    assert status == "success"
    assert detail == ""
