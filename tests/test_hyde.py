from src.main import hypothetical_answer
from src.task3_helpers import rewrite_query
def test_hyde_returns_text():
    assert "policy" in hypothetical_answer("wfh rules?").lower()
def test_rewrite_expands_wfh():
    assert "work from home" in rewrite_query("wfh rules?")[0]
