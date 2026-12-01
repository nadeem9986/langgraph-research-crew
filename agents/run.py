"""python -m agents.run "your goal"   (set LLM_PROVIDER, see agents/llm.py)"""
import sys, json
from agents.graph import build_graph
from agents.llm import chat
from agents.tools import web_search

def main():
    goal = " ".join(sys.argv[1:]) or "What is retrieval augmented generation and where does it fail?"
    app = build_graph(lambda m: chat(m, max_tokens=1500), web_search)
    out = app.invoke({"goal": goal, "findings": [], "log": [], "scores": []})
    print("\n".join(out["log"])); print("\n" + out["report"])
    open("out.json", "w").write(json.dumps({k: out[k] for k in ("goal", "plan", "score", "verdict", "report", "log")}, indent=1))

if __name__ == "__main__":
    main()
