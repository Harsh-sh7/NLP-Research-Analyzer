import re

import pytest

from backend.agent.nodes import researcher, scraper, synthesizer
from backend.agent import graph

TASKS = ["alpha history", "beta pricing", "gamma safety", "delta market", "epsilon future"]


@pytest.fixture(autouse=True)
def fake_web(monkeypatch):
    """Every sub-question returns five pages about its own first word."""
    def search(query, max_results=5):
        topic = query.split()[0]
        return [{"title": topic, "url": f"https://{topic}.test/{i}", "snippet": topic}
                for i in range(max_results)]

    def page(url):
        topic = re.search(r"//(\w+)\.", url).group(1)
        return f"{topic} facts explained here " * 400

    monkeypatch.setenv("RETRIEVAL_MODE", "tfidf")
    monkeypatch.setattr(researcher, "web_search", search)
    monkeypatch.setattr(researcher.time, "sleep", lambda _s: None)
    monkeypatch.setattr(scraper, "scrape_url", page)


def run_research(**state):
    state = {"research_query": "topic", "task_list": TASKS, **state}
    state.update(researcher.researcher_node(state))
    state.update(scraper.scraper_node(state))
    return state


def topics_in(text):
    return set(re.findall(r"\[Source: https://(\w+)\.", text))


def test_every_sub_question_gets_a_page_and_reaches_the_writer():
    state = run_research()
    expected = {task.split()[0] for task in TASKS}
    assert {re.search(r"//(\w+)\.", u).group(1) for u in state["scraped_urls"]} == expected
    assert topics_in(synthesizer.build_context(state["context_library"])) == expected


def test_revision_puts_new_evidence_first_and_skips_old_pages():
    first = run_research()
    second = run_research(**{**first, "reviewer_feedback": "zeta missing", "research_query": "zeta"})
    new_urls = second["scraped_urls"][len(first["scraped_urls"]):]
    assert new_urls and not set(new_urls) & set(first["scraped_urls"])
    assert second["context_library"][0].split("]")[0].endswith(tuple(new_urls))


def test_context_never_cuts_a_passage_in_half():
    passages = ["x" * 5000, "y" * 5000, "z" * 5000]
    assert synthesizer.build_context(passages, budget=12000) == "x" * 5000 + "\n\n" + "y" * 5000


@pytest.mark.parametrize("state, expected", [
    ({"status": "complete", "revision_count": 1}, "end"),
    ({"status": "needs_revision", "revision_count": 1}, "researcher"),
    ({"status": "needs_revision", "revision_count": 2}, "end"),
])
def test_review_decision(state, expected):
    assert graph.review_decision(state) == expected
