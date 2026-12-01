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
