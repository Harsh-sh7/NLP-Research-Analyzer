from backend.agent.nodes.researcher import interleave, research_queries
from backend.agent.tools.retrieval import chunk_text, top_passages
from backend.agent.tools.scrape_tool import scrape_url

MAX_PAGES = 6
MAX_PASSAGES_PER_PAGE = 30  # about 4,500 words; keeps embedding time bounded on small servers
PASSAGES_PER_QUERY = 3


def scraper_node(state):
    already_scraped = state.get("scraped_urls", [])
    found = dict.fromkeys(r["url"] for r in state.get("search_results", []) if r.get("url"))
    urls = [url for url in found if url not in already_scraped][:MAX_PAGES]

    passages, sources = [], []
    for url in urls:
        text = scrape_url(url)
        if len(text) < 100:
            continue
        for chunk in chunk_text(text)[:MAX_PASSAGES_PER_PAGE]:
            passages.append(chunk)
            sources.append(url)

    # Rank across all pages together. Interleaving puts each sub-question's best passage
    # first, so every one is represented even when the prompt budget cuts the list short.
    ranked = top_passages(passages, research_queries(state), k=PASSAGES_PER_QUERY)
    chosen = list(dict.fromkeys(interleave(ranked)))

    context = [f"[Source: {sources[i]}]\n{passages[i]}" for i in chosen]
    citations = {passages[i][:100]: sources[i] for i in chosen}

    return {
        # Newest first: after a rejected draft, the writer must see the new evidence.
        "context_library": context + state.get("context_library", []),
        "citations": {**state.get("citations", {}), **citations},
        "scraped_urls": already_scraped + urls,
        "status": "scraping_complete"
    }
