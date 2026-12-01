import json
from agents.graph import build_graph, parse_json

def fake_search(q): return [{"title": "T", "url": "https://x.test/a", "snippet": "s"}]

def make_llm(scores):
    """Fake model: planner JSON, worker bullets, judge JSON with scripted scores, writer text."""
    it = iter(scores); calls = []
    def llm(msgs):
        p = msgs[-1]["content"]; calls.append(p[:30])
        if p.startswith("Goal:") and "Split it into" in p: return 'Sure! ```json\n{"facts":"f","evidence":"e","risks":"r"}\n```'
        if "worker." in p: return "- point [https://x.test/a]"
        if "Score 0-10" in p: return json.dumps({"score": next(it), "feedback": "add numbers"})
        return "REPORT"
    llm.calls = calls; return llm

def run(scores, **kw):
    llm = make_llm(scores)
    return build_graph(llm, fake_search, **kw).invoke({"goal": "g", "findings": [], "log": [], "scores": []}), llm

def test_parse_json_in_fences(): assert parse_json('x ```{"a": 1}``` y') == {"a": 1}

def test_three_workers_and_accept():
    out, _ = run([9])
    assert sorted(f["role"] for f in out["findings"]) == ["evidence", "facts", "risks"]
    assert out["verdict"] == "accept" and out["report"] == "REPORT"

def test_revise_loop_then_accept():
    out, _ = run([3, 8])
    assert len(out["findings"]) == 6 and out["verdict"] == "accept" and out["round"] == 1
    assert any("judge r0: score=3.0 verdict=revise" in l for l in out["log"])

def test_stops_after_max_rounds_with_note():
    out, _ = run([2, 2], max_rounds=2)
    assert out["verdict"] == "accept_best_effort" and "Treat as a draft" in out["report"]

def test_bad_planner_json_falls_back():
    llm = make_llm([9]); orig = llm
    def bad(msgs):
        return "no json here" if "Split it into" in msgs[-1]["content"] else orig(msgs)
    out = build_graph(bad, fake_search).invoke({"goal": "g", "findings": [], "log": [], "scores": []})
    assert out["plan"]["facts"].startswith("facts for")

def test_writer_uses_best_scoring_round():
    """A revision can score worse than the first try: the report must come from the best round, and the note shows that score."""
    seen = []
    base = make_llm([6, 3])
    def llm(msgs):
        p = msgs[-1]["content"]
        if p.startswith("Goal:") and "Combine into" in p: seen.append(p)
        if "worker." in p: return f"- text for round [{'rev' if 'reviewer asked' in p else 'first'}]"
        return base(msgs)
    out = build_graph(llm, fake_search).invoke({"goal": "g", "findings": [], "log": [], "scores": []})
    assert "[first]" in seen[0] and "[rev]" not in seen[0]
    assert "6.0/10" in out["report"]


def test_judge_retries_then_parses():
    from agents.graph import build_graph
    calls = {"judge": 0}
    def llm(m):
        t = m[0]["content"]
        if "Score 0-10" in t:
            calls["judge"] += 1
            return "not json at all" if calls["judge"] == 1 else '{"score": 9, "feedback": "ok"}'
        if "Split it into" in t: return '{"facts":"a","evidence":"b","risks":"c"}'
        return "text"
    out = build_graph(llm, lambda q: [{"title": "t", "url": "u", "snippet": "b"}]).invoke({"goal": "g", "findings": [], "log": [], "scores": []})
    assert out["score"] == 9.0 and out["verdict"] == "accept"


def test_openai_preset(monkeypatch):
    """LLM_PROVIDER=openai reads OPENAI_API_KEY and defaults to the OpenAI API with gpt-4o-mini. No network call."""
    from agents import llm as llm_mod
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    for v in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(v, raising=False)
    base, key, model = llm_mod._conf()
    assert base == "https://api.openai.com/v1" and key == "sk-test" and model == "gpt-4o-mini"
