r"""Planner -> 3 parallel workers -> judge -> (revise | finish).

  START -> planner -> [worker x3 in parallel via Send] -> judge --(score < bar and rounds left)--> workers (with feedback)
                                                            \--(good enough or out of rounds)--> writer -> END

State is a TypedDict. `findings` uses an `add` reducer so the three parallel workers append safely.
The LLM and the search tool are injected, so the graph can be tested with fakes (see tests/)."""
import json, operator, re
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

ROLES = ["facts", "evidence", "risks"]   # the three workers: what is true, what supports it, what could go wrong

class State(TypedDict, total=False):
    goal: str
    plan: dict                     # role -> subtask
    findings: Annotated[list, operator.add]
    feedback: str
    round: int
    score: float
    verdict: str
    report: str
    log: Annotated[list, operator.add]
    scores: Annotated[list, operator.add]   # (round, score) per judge call, so the writer can use the best round

def parse_json(text):
    """Pull the first {...} block out of a model reply (models often wrap JSON in prose or code fences)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m: raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))

def build_graph(llm, search, max_rounds=2, bar=7.0):
    def planner(state):
        prompt = (f"Goal: {state['goal']}\nSplit it into exactly 3 subtasks for 3 workers. Roles: "
                  "facts (core facts and definitions), evidence (data, sources, examples), risks (limits, counterpoints, what could go wrong). "
                  'Reply with JSON only: {"facts": "...", "evidence": "...", "risks": "..."}')
        try:
            plan = parse_json(llm([{"role": "user", "content": prompt}]))
            plan = {r: str(plan[r]) for r in ROLES}
        except Exception:
            plan = {r: f"{r} for: {state['goal']}" for r in ROLES}   # fall back to a plain split
        return {"plan": plan, "round": 0, "log": [f"planner: {plan}"]}

    def fan_out(state):
        return [Send("worker", {"goal": state["goal"], "role": r, "task": state["plan"][r],
                                "feedback": state.get("feedback", ""), "round": state["round"]}) for r in ROLES]

    def worker(s):
        hits = search(f"{s['goal']} {s['task']}"[:200])
        src = "\n".join(f"- {h['title']} ({h['url']}): {h['snippet']}" for h in hits)
        fb = f"\nA reviewer asked for this fix: {s['feedback']}" if s["feedback"] else ""
        prompt = (f"You are the '{s['role']}' worker. Overall goal: {s['goal']}\nYour subtask: {s['task']}{fb}\n"
                  f"Sources:\n{src}\n\nWrite 3 to 5 short bullet points using only the sources. Cite source URLs in brackets. "
                  "If the sources do not support a point, say so instead of guessing.")
        out = llm([{"role": "user", "content": prompt}])
        return {"findings": [{"role": s["role"], "round": s["round"], "text": out, "sources": [h["url"] for h in hits if h["url"]]}],
                "log": [f"worker[{s['role']}] r{s['round']}: {len(hits)} sources"]}

    def judge(state):
        cur = [f for f in state["findings"] if f["round"] == state["round"]]
        body = "\n\n".join(f"## {f['role']}\n{f['text']}" for f in cur)
        prompt = (f"Goal: {state['goal']}\nWorker output:\n{body}\n\nScore 0-10 how well this answers the goal with supported claims "
                  'and cited sources. Reply with JSON only: {"score": number, "feedback": "one concrete fix"}')
        score, fb = None, ""
        for attempt in range(3):   # the judge model sometimes answers in prose or with an empty/odd reply: retry, then salvage a number
            reply = ""
            try:
                reply = llm([{"role": "user", "content": prompt + ("" if attempt == 0 else "\nYour last reply was not valid JSON. Reply with ONLY the JSON object.")}])
                j = parse_json(reply); score, fb = float(j["score"]), str(j.get("feedback", "")); break
            except Exception:
                m = re.search(r"score\W{0,6}(\d+(?:\.\d+)?)", reply or "", re.I)
                if m and 0 <= float(m.group(1)) <= 10: score, fb = float(m.group(1)), (reply or "")[:300]; break
        if score is None: score, fb = 0.0, "Judge reply was not valid JSON after 3 tries; tighten and cite sources."
        verdict = "accept" if score >= bar else ("revise" if state["round"] + 1 < max_rounds else "accept_best_effort")
        return {"score": score, "feedback": fb, "verdict": verdict, "round": state["round"] + (1 if verdict == "revise" else 0),
                "scores": [(state["round"], score)],
                "log": [f"judge r{state['round']}: score={score} verdict={verdict}"]}

    def route(state):
        return "revise" if state["verdict"] == "revise" else "write"

    def writer(state):
        best_round, best = max(state["scores"], key=lambda x: (x[1], x[0])) if state.get("scores") else (0, 0.0)   # a revision can score worse: keep the best round
        cur = [f for f in state["findings"] if f["round"] == best_round]
        body = "\n\n".join(f"## {f['role']}\n{f['text']}" for f in cur)
        note = "" if state["verdict"] == "accept" else f"\n\n> Note: judge score {best}/10 (best of {len(state['scores'])} rounds) after {max_rounds} rounds. Treat as a draft. Last feedback: {state['feedback']}"
        out = llm([{"role": "user", "content": f"Goal: {state['goal']}\nCombine into a short report with a 2-sentence summary then the sections. Keep citations. Use only facts, numbers and URLs that appear in the findings below; add nothing new.\n\n{body}"}])
        return {"report": out + note, "log": ["writer: done"]}

    g = StateGraph(State)
    g.add_node("planner", planner); g.add_node("worker", worker); g.add_node("judge", judge); g.add_node("writer", writer)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["worker"])
    g.add_edge("worker", "judge")
    g.add_conditional_edges("judge", lambda s: fan_out(s) if s["verdict"] == "revise" else "writer", ["worker", "writer"])
    g.add_edge("writer", END)
    return g.compile()
