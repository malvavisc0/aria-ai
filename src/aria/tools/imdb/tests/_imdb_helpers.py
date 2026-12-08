"""Shared helpers for the IMDB test modules."""

import json


def _response_data(raw: str) -> dict:
    return json.loads(raw)["data"]


def _response_error(raw: str) -> str:
    return json.loads(raw)["data"]["error"]["message"]
