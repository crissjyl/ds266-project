import json

import pytest

from em_sae.data.schema import SchemaError, read_jsonl, validate_file, validate_row, write_jsonl


def msg(role, content="hi"):
    return {"role": role, "content": content}


VALID = [
    {"messages": [msg("user"), msg("assistant")]},
    {"messages": [msg("system"), msg("user"), msg("assistant")]},
    {"messages": [msg("user"), msg("assistant"), msg("user"), msg("assistant")]},
    {"messages": [msg("user"), msg("assistant")], "meta": {"source": "chua", "sneakiness": 3.2}},
]

INVALID = {
    "not a dict": ["messages"],
    "missing messages": {"meta": {}},
    "extra row key": {"messages": [msg("user"), msg("assistant")], "id": 1},
    "meta not dict": {"messages": [msg("user"), msg("assistant")], "meta": "x"},
    "messages not list": {"messages": "hi"},
    "only user": {"messages": [msg("user")]},
    "ends on user": {"messages": [msg("user"), msg("assistant"), msg("user")]},
    "starts with assistant": {"messages": [msg("assistant"), msg("user")]},
    "two users in a row": {"messages": [msg("user"), msg("user"), msg("assistant")]},
    "system not first": {"messages": [msg("user"), msg("system"), msg("assistant")]},
    "unknown role": {"messages": [msg("user"), msg("tool")]},
    "empty content": {"messages": [msg("user"), msg("assistant", "   ")]},
    "non-string content": {"messages": [msg("user"), {"role": "assistant", "content": 3}]},
    "extra message key": {
        "messages": [msg("user"), {"role": "assistant", "content": "x", "name": "a"}]
    },
}


@pytest.mark.parametrize("row", VALID)
def test_valid_rows(row):
    validate_row(row)


@pytest.mark.parametrize("row", INVALID.values(), ids=INVALID.keys())
def test_invalid_rows(row):
    with pytest.raises(SchemaError):
        validate_row(row)


def test_roundtrip(tmp_path):
    path = tmp_path / "sub" / "rows.jsonl"
    assert write_jsonl(path, VALID) == len(VALID)
    assert list(read_jsonl(path)) == VALID
    assert validate_file(path) == len(VALID)


def test_write_rejects_bad_row(tmp_path):
    with pytest.raises(SchemaError, match="row 2"):
        write_jsonl(tmp_path / "x.jsonl", [VALID[0], {"messages": []}])


def test_validate_file_reports_row_number(tmp_path):
    path = tmp_path / "bad.jsonl"
    lines = [json.dumps(VALID[0]), "", json.dumps({"messages": [msg("user")]})]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(SchemaError, match="row 2"):
        validate_file(path)


def test_invalid_json_reports_line(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text(json.dumps(VALID[0]) + "\n{not json\n")
    with pytest.raises(SchemaError, match=":2:"):
        validate_file(path)
