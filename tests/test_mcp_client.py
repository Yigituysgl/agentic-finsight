import pytest

from agentic_finsight.mcp_client import parse_tool_result


def test_parses_json_from_single_text_block():
    result = [
        {
            "type": "text",
            "text": '[{"ticker": "MSFT", "cik": "0000789019"}]',
            "id": "lc_1",
        }
    ]

    parsed = parse_tool_result(result)

    assert parsed == [{"ticker": "MSFT", "cik": "0000789019"}]


def test_rejects_result_without_text_block():
    result = [{"type": "image", "data": "abc"}]

    with pytest.raises(ValueError):
        parse_tool_result(result)


def test_rejects_plain_string_result():
    with pytest.raises(TypeError):
        parse_tool_result("not a list")
