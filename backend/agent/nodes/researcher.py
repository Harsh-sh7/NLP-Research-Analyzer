import time
from itertools import zip_longest

from backend.agent.tools.search_tool import web_search


def interleave(groups):
    """First item of every group, then every second item, and so on.

    Later steps cut lists short to fit limits. Interleaving by sub-question means a cut
    drops the weakest results of each one instead of dropping whole sub-questions.
    """
    return [item for row in zip_longest(*groups) for item in row if item is not None]


def research_queries(state) -> list[str]:
    """The sub-questions, plus the reviewer's feedback when a draft was rejected."""
    queries = list(state.get("task_list", []))
    feedback = state.get("reviewer_feedback", "")
    if feedback:
        queries.append(f"{state['research_query']} {feedback}")
    return queries


def researcher_node(state):
    results = []
    for query in research_queries(state):
        results.append(web_search(query, max_results=5))
        time.sleep(0.5)

    return {
        "search_results": interleave(results),
        "status": "research_complete"
    }
