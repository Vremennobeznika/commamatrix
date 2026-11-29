from unittest.mock import Mock

import pytest

from commamatrix.builtin.web_utils import tools


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [2, 5])
async def test_site_preference_keeps_available_results_once(monkeypatch, limit):
    provider = Mock()
    provider.text.return_value = [
        {"href": "https://preferred.example/first"},
        {"href": "https://other.example/second"},
    ]
    monkeypatch.setattr(tools, "DDGS", Mock(return_value=provider))

    output = await tools.do_search("query", limit, ["preferred.example"], 10, 2000)

    assert output.split("\n\n---\n\n") == [
        "https://preferred.example/first",
        "https://other.example/second",
    ]
