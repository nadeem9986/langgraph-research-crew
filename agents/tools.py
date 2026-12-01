"""Worker tools. `web_search` uses DuckDuckGo through the free `ddgs` package (no key)."""
def web_search(query, n=4):
    try:
        from ddgs import DDGS
        res = DDGS().text(query, max_results=n)
        return [{"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")} for r in res]
    except Exception as e:  # network or rate limit: the worker will say it had no sources
        return [{"title": "search failed", "url": "", "snippet": repr(e)[:120]}]
