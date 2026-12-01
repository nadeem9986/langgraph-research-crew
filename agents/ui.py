"""Local web UI: watch the planner, workers and judge live, then read the report.

  python -m agents.ui            then open http://localhost:8000
  python -m agents.ui --demo     fake model and fake search, no key, no cost (to see how the UI looks)

Uses only the Python standard library for the server. Real runs use the same LLM_PROVIDER settings as agents.run."""
import json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from agents.graph import build_graph

EVENTS, LOCK, STATE = [], threading.Lock(), {"running": False, "goal": "", "provider": "", "plan": {}}

def emit(kind, **data):
    with LOCK:
        EVENTS.append({"i": len(EVENTS), "t": round(time.time(), 2), "kind": kind, **data})

def classify(messages):
    p = messages[-1]["content"] if messages else ""
    m = re.search(r"You are the '(\w+)' worker", p)
    if m: return "worker", m.group(1)
    if "Split it into exactly 3 subtasks" in p: return "planner", ""
    if "Score 0-10" in p: return "judge", ""
    if "Combine into a short report" in p: return "writer", ""
    return "other", ""

def wrap_llm(llm):
    def f(messages):
        node, role = classify(messages); t0 = time.time()
        emit("llm_start", node=node, role=role, prompt=messages[-1]["content"][:2500])
        try:
            out = llm(messages)
        except Exception as e:
            emit("llm_error", node=node, role=role, error=str(e)[:300]); raise
        emit("llm_end", node=node, role=role, secs=round(time.time() - t0, 1), chars=len(out), reply=out[:2500])
        return out
    return f

def wrap_search(search):
    def f(q, *a, **k):
        role = next((r for r, t in STATE["plan"].items() if t and t[:60] in q), "")   # which worker asked (its task text is in the query)
        emit("search_start", query=q[:200], role=role); t0 = time.time()
        hits = search(q, *a, **k)
        emit("search_end", query=q[:200], role=role, n=len([h for h in hits if h["url"]]), secs=round(time.time() - t0, 1),
             hits=[{"title": h["title"][:120], "url": h["url"], "snippet": h["snippet"][:200]} for h in hits])
        return hits
    return f

def demo_llm(messages):
    node, role = classify(messages); time.sleep(1.5 + (hash(role) % 3) * 0.6)
    if node == "planner":
        return json.dumps({"facts": "Define the topic and its core ideas", "evidence": "Find data, studies and examples", "risks": "List limits and failure modes"})
    if node == "worker":
        return f"- ({role}) Demo point one, backed by a source [https://example.com/a]\n- ({role}) Demo point two [https://example.com/b]\n- ({role}) Demo point three, the sources do not say more."
    if node == "judge": return '{"score": 8, "feedback": "Add one more concrete example."}'
    return "Summary: this is a demo report. Nothing here is real.\n\n## facts\n- Demo\n\n## evidence\n- Demo\n\n## risks\n- Demo"

def demo_search(q, n=4):
    time.sleep(1.0)
    return [{"title": f"Demo source {i}", "url": f"https://example.com/{i}", "snippet": "demo"} for i in range(1, 4)]

def run_job(goal, demo):
    try:
        if demo: llm, search = demo_llm, demo_search
        else:
            from agents.llm import chat; from agents.tools import web_search
            llm, search = (lambda m: chat(m, max_tokens=1500)), web_search
        app = build_graph(wrap_llm(llm), wrap_search(search))
        emit("start", goal=goal, provider=STATE["provider"])
        emit("node_start", node="planner")
        for upd in app.stream({"goal": goal, "findings": [], "log": [], "scores": []}, stream_mode="updates"):
            for node, v in upd.items():
                v = v or {}
                if node == "planner":
                    STATE["plan"] = v.get("plan", {}); emit("planner", plan=STATE["plan"])
                elif node == "worker":
                    for f in v.get("findings", []): emit("worker", role=f["role"], round=f["round"], text=f["text"], sources=f["sources"])
                elif node == "judge":
                    emit("judge", score=v.get("score"), verdict=v.get("verdict"), feedback=v.get("feedback", ""), round=v["scores"][0][0])
                elif node == "writer":
                    emit("report", text=v.get("report", ""))
        emit("done")
    except Exception as e:
        emit("error", error=f"{type(e).__name__}: {str(e)[:500]}")
    finally:
        STATE["running"] = False

class H(BaseHTTPRequestHandler):
    demo = False
    def log_message(self, *a): pass
    def _send(self, code, body, ctype):
        b = body.encode(); self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.startswith("/events"):
            since = int(self.path.split("since=")[-1] or 0) if "since=" in self.path else 0
            with LOCK: ev = EVENTS[since:]
            return self._send(200, json.dumps({"events": ev, "running": STATE["running"], "goal": STATE["goal"], "provider": STATE["provider"]}), "application/json")
        self._send(200, PAGE, "text/html; charset=utf-8")
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); goal = json.loads(self.rfile.read(n) or b"{}").get("goal", "").strip()
        if STATE["running"] or not goal: return self._send(409, '{"error":"busy or empty"}', "application/json")
        if not self.demo:
            p = os.getenv("LLM_PROVIDER", "pollinations")
            from agents.llm import PRESETS
            kv = PRESETS.get(p, (0, None))[1]
            if kv and not (os.getenv("LLM_API_KEY") or os.getenv(kv)):
                return self._send(400, json.dumps({"error": f"{kv} is not set. Stop the UI, export it, start again."}), "application/json")
        STATE["plan"] = {}
        with LOCK: EVENTS.clear()
        STATE.update(running=True, goal=goal, provider="demo (fake)" if self.demo else f"{os.getenv('LLM_PROVIDER', 'pollinations')} / {os.getenv('LLM_MODEL', 'default model')}")
        threading.Thread(target=run_job, args=(goal, self.demo), daemon=True).start()
        self._send(200, "{}", "application/json")

def main():
    demo = "--demo" in sys.argv; H.demo = demo
    port = int(os.getenv("PORT", "8000"))
    print(f"Open http://localhost:{port}   ({'DEMO mode, fake model' if demo else 'provider: ' + os.getenv('LLM_PROVIDER', 'pollinations')})")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Research crew</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--p:#6D3FD9;--p2:#9B6CFF;--pd:#4B24A8;--pc:#EFE7FF;--pc2:#F7F2FF;--bg:#FFFFFF;--on:#1B1530;--onv:#6B6482;--ok:#5B2FC4;--er:#B3261E;--erc:#FDECEA;--sh:0 10px 30px rgba(109,63,217,.10),0 2px 6px rgba(27,21,48,.05)}
*{box-sizing:border-box}body{margin:0;font:15px/1.55 "Google Sans",Roboto,Inter,system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--on)}
.top{background:linear-gradient(135deg,#F4EDFF 0%,#FFFFFF 55%,#F1E8FF 100%);padding:38px 24px 34px;border-radius:0 0 36px 36px}.top-in{max-width:1100px;margin:auto}
h1{font-size:34px;font-weight:700;letter-spacing:-.5px;margin:0 0 4px;display:flex;align-items:center;gap:14px}
h1 span{background:linear-gradient(90deg,var(--pd),var(--p2));-webkit-background-clip:text;background-clip:text;color:transparent}
h1 i{width:46px;height:46px;border-radius:16px;background:linear-gradient(135deg,var(--p),var(--p2));color:#fff;display:grid;place-items:center;font-style:normal;font-size:22px;box-shadow:0 8px 20px rgba(109,63,217,.35)}
.sub{color:var(--onv);margin:0 0 22px 60px;font-size:14.5px}@media(max-width:600px){.sub{margin-left:0}}
.bar{display:flex;gap:12px;flex-wrap:wrap;background:#fff;padding:8px;border-radius:36px;box-shadow:var(--sh)}
input{flex:1;min-width:240px;height:52px;padding:0 20px;border-radius:26px;border:0;background:transparent;color:var(--on);font:inherit;font-size:16px;outline:0}
button{height:52px;padding:0 30px;border-radius:26px;border:0;background:linear-gradient(135deg,var(--p),var(--p2));color:#fff;font:600 15px inherit;font-family:inherit;cursor:pointer;box-shadow:0 6px 16px rgba(109,63,217,.35);transition:.2s}
button:hover{transform:translateY(-1px);box-shadow:0 10px 22px rgba(109,63,217,.45)}button:disabled{background:var(--pc);color:#6D3FD980;box-shadow:none;cursor:wait;transform:none}
main{padding:26px 24px 70px;max-width:1100px;margin:auto}.meta{color:var(--onv);font-size:13.5px;margin-bottom:16px;min-height:20px;text-align:center}
h2{font-size:13px;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;color:var(--p);margin:32px 0 12px}
.flow{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:16px}@media(max-width:850px){.flow{grid-template-columns:1fr}}.wide{margin-bottom:6px}.wide>.workers{margin-top:14px}
.box{background:#fff;border-radius:24px;padding:20px;box-shadow:var(--sh);transition:.3s;position:relative}
.box h3{margin:0 0 12px;font-size:15px;font-weight:600;color:var(--on);display:flex;align-items:center;gap:10px}
.box h3 em{font-style:normal;width:28px;height:28px;border-radius:10px;background:var(--pc);color:var(--p);display:grid;place-items:center;font-size:13px;font-weight:700}
.st{display:inline-flex;align-items:center;gap:6px;height:28px;padding:0 14px;border-radius:14px;font-size:12.5px;font-weight:600}
.idle{background:#F3F0F8;color:var(--onv)}.working{background:linear-gradient(135deg,var(--p),var(--p2));color:#fff}.done{background:var(--pc);color:var(--ok)}.done::before{content:"\2713"}.err{background:var(--erc);color:var(--er)}
.working::before{content:"";width:10px;height:10px;border-radius:50%;border:2px solid currentColor;border-right-color:transparent;animation:sp .8s linear infinite}@keyframes sp{to{transform:rotate(360deg)}}
.box:has(.working){box-shadow:0 14px 40px rgba(109,63,217,.28);transform:translateY(-2px)}
.workers{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}@media(max-width:850px){.workers{grid-template-columns:1fr}}
.workers .box{background:var(--pc2);box-shadow:none}.workers .box:has(.working){background:#fff;box-shadow:0 12px 32px rgba(109,63,217,.25)}
.feed{margin-top:14px;max-height:520px;overflow:auto;display:flex;flex-direction:column;gap:8px}
.step{border-radius:16px;padding:10px 14px;font-size:13px;background:var(--pc2);animation:in .35s}.workers .step{background:#fff}@keyframes in{from{transform:translateY(8px);opacity:0}}
.step b{font-weight:600;color:var(--pd)}.step.res{background:var(--pc)}.workers .step.res{background:var(--pc)}.step.err{background:var(--erc)}.step .sm{color:var(--onv);font-size:12px;word-break:break-all}
details summary{cursor:pointer;color:var(--p);font-size:12.5px;margin-top:4px;font-weight:500}details pre{white-space:pre-wrap;margin:6px 0 0;font:12px/1.5 ui-monospace,monospace;color:var(--on);max-height:260px;overflow:auto}
.txt{white-space:pre-wrap;font-size:13.5px;color:var(--on);margin-top:12px}.small{font-size:12.5px;color:var(--onv);word-break:break-all;margin-left:6px}
#log{background:#FAF8FF;border-radius:20px;padding:14px 18px;font:12.5px/1.7 ui-monospace,"Roboto Mono",monospace;max-height:280px;overflow:auto;color:var(--onv)}
#report{white-space:pre-wrap;background:linear-gradient(180deg,#fff,#FAF7FF);border-radius:28px;padding:28px 30px;box-shadow:0 18px 50px rgba(109,63,217,.18);display:none;font-size:15.5px;line-height:1.7}
a{color:var(--p)}.score{font-size:44px;font-weight:700;line-height:1.1;margin-top:10px;background:linear-gradient(90deg,var(--pd),var(--p2));-webkit-background-clip:text;background-clip:text;color:transparent}.score .small{font-size:12px;-webkit-text-fill-color:var(--onv)}
</style></head><body>
<div class="top"><div class="top-in"><h1><i>&#10022;</i><span>Research crew</span></h1><p class="sub">Four AI roles research your question together. Watch every step live.</p><div class="bar"><input id="goal" placeholder="Ask a research question..." value="What is retrieval augmented generation and where does it fail?"><button id="go">Run research</button></div></div></div>
<main><div class="meta" id="meta">Idle. Type a question and press Run.</div>
<div class="flow">
<div class="box scr"><h3><em>1</em>Planner</h3><span class="st idle" id="s-planner">waiting</span><div class="txt" id="t-planner"></div><div class="feed" id="feed-planner"></div></div>
<div class="box scr"><h3><em>3</em>Judge</h3><span class="st idle" id="s-judge">waiting</span><div id="t-judge"></div><div class="feed" id="feed-judge"></div></div>
<div class="box scr"><h3><em>4</em>Writer</h3><span class="st idle" id="s-writer">waiting</span><div class="feed" id="feed-writer"></div></div>
</div>
<div class="box scr wide"><h3><em>2</em>Workers <span class="small">3 run in parallel</span></h3><span class="st idle" id="s-workers">waiting</span> <span class="small" id="t-workers"></span><div class="workers" id="workers"></div></div>
<h2>Final report</h2><div id="report"></div>
<h2>Live log</h2><div id="log"></div></main>
<script>
let since=0,timer=null,t0=0;const $=id=>document.getElementById(id);
const roles=["facts","evidence","risks"];
function st(id,cls,txt){const e=$(id);e.className="st "+cls+(cls=="working"?" pulse":"");e.textContent=txt}
function esc(s){return String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]))}
function reset(){since=0;$("log").innerHTML="";$("report").style.display="none";$("workers").innerHTML="";$("t-planner").textContent="";$("t-judge").innerHTML="";["planner","judge","writer"].forEach(n=>$("feed-"+n).innerHTML="");$("t-workers").textContent="";
 ["planner","workers","judge","writer"].forEach(n=>st("s-"+n,"idle","waiting"));
 roles.forEach(r=>{$("workers").insertAdjacentHTML("beforeend",`<div class="box wk" id="w-${r}"><h3>${r}</h3><span class="st idle" id="ws-${r}">waiting</span><div class="feed" id="feed-${r}"></div></div>`)})}
function log(e,msg){const d=document.createElement("div");d.textContent=((e.t-t0).toFixed(1)).padStart(6)+"s  "+msg;$("log").appendChild(d);$("log").scrollTop=1e9}
let wdone={};
function step(target,html,cls){const f=$(target);if(!f)return;const d=document.createElement("div");d.className="step "+(cls||"");d.innerHTML=html;f.appendChild(d);f.scrollTop=1e9}
function det(label,t){return `<details><summary>${label}</summary><pre>${esc(t)}</pre></details>`}
function feed(e){const t=e.role?"feed-"+e.role:"feed-"+(e.node||"planner");const who=e.role?"":"<b>"+e.node+"</b> ";
 if(e.kind=="search_start")step(e.role?"feed-"+e.role:"feed-planner","<b>Searching the web</b><div class='sm'>"+esc(e.query)+"</div>");
 else if(e.kind=="search_end")step(e.role?"feed-"+e.role:"feed-planner","<b>Found "+e.n+" sources</b> in "+e.secs+"s"+e.hits.filter(h=>h.url).map(h=>"<div class='sm'>&bull; "+esc(h.title)+"<br><a href='"+esc(h.url)+"' target=_blank>"+esc(h.url)+"</a></div>").join(""),"res");
 else if(e.kind=="llm_start")step(t,"<b>Asking the model</b>"+det("show prompt",e.prompt));
 else if(e.kind=="llm_end")step(t,"<b>Model replied</b> in "+e.secs+"s ("+e.chars+" chars)"+det("show reply",e.reply),"res");
 else if(e.kind=="llm_error")step(t,"<b>Model error</b><div class='sm'>"+esc(e.error)+"</div>","err");
 else if(e.kind=="judge")step("feed-judge","<b>Scored</b> round "+e.round+": <b>"+e.score+"/10</b>, verdict "+e.verdict+"<div class='sm'>"+esc(e.feedback)+"</div>","res");
 else if(e.kind=="planner")step("feed-planner","<b>Plan ready</b>: 3 jobs handed to the workers","res");
 else if(e.kind=="report")step("feed-writer","<b>Report finished</b>","res")}
function handle(e){feed(e);
 if(e.kind=="start"){t0=e.t;log(e,"started: "+e.goal)}
 else if(e.kind=="llm_start"){const n=e.node;if(n=="worker"){st("ws-"+e.role,"working","thinking");st("s-workers","working","working");log(e,"worker "+e.role+": asking the model")}
   else{st("s-"+n,"working","thinking");log(e,n+": asking the model")}}
 else if(e.kind=="llm_end"){log(e,(e.role?"worker "+e.role:e.node)+": model replied in "+e.secs+"s")}
 else if(e.kind=="llm_error"){log(e,"MODEL ERROR in "+e.node+": "+e.error)}
 else if(e.kind=="search_start"){st("s-workers","working","searching");log(e,"web search: "+e.query)}
 else if(e.kind=="search_end"){log(e,"web search returned "+e.n+" sources in "+e.secs+"s")}
 else if(e.kind=="planner"){st("s-planner","done","done");$("t-planner").textContent=roles.map(r=>r+": "+(e.plan[r]||"")).join("\n\n")}
 else if(e.kind=="worker"){st("ws-"+e.role,"done","round "+e.round+" done");
   wdone[e.round]=(wdone[e.round]||0)+1;$("t-workers").textContent="round "+e.round+": "+wdone[e.round]+" of 3 finished";if(wdone[e.round]>=3)st("s-workers","done","round "+e.round+" done");log(e,"worker "+e.role+" finished round "+e.round)}
 else if(e.kind=="judge"){const ok=e.verdict=="accept";st("s-judge","done","verdict: "+e.verdict);
   $("t-judge").insertAdjacentHTML("beforeend",`<div class="score">${e.score}/10 <span class="small">round ${e.round}</span></div><div class="txt">${esc(e.feedback)}</div>`);
   log(e,"judge: score "+e.score+", verdict "+e.verdict);
   if(e.verdict=="revise"){roles.forEach(r=>st("ws-"+r,"idle","revising"));st("s-workers","working","revising")}else st("s-writer","working","waiting")}
 else if(e.kind=="report"){st("s-writer","done","done");$("report").style.display="block";$("report").textContent=e.text;log(e,"writer: report ready")}
 else if(e.kind=="done"){log(e,"finished")}
 else if(e.kind=="error"){["planner","workers","judge","writer"].forEach(n=>{if($("s-"+n).classList.contains("working"))st("s-"+n,"err","failed")});log(e,"ERROR: "+e.error);$("meta").textContent="Failed: "+e.error}}
async function poll(){try{const r=await(await fetch("/events?since="+since)).json();r.events.forEach(handle);since+=r.events.length;
 if(r.running&&!timer){timer=setInterval(poll,700);$("go").disabled=true}
 if(r.running){$("meta").textContent="Running with "+r.provider+": "+r.goal}else{if(timer){clearInterval(timer);timer=null;$("go").disabled=false;if(!$("meta").textContent.startsWith("Failed"))$("meta").textContent="Finished. "+r.provider}else if(since>0&&!$("meta").textContent.startsWith("Failed")){$("meta").textContent="Finished. "+r.provider}else if(since==0){$("meta").textContent="Idle. Type a question and press Run."}}}catch(e){}}
$("go").onclick=async()=>{reset();wdone={};$("go").disabled=true;const r=await fetch("/run",{method:"POST",body:JSON.stringify({goal:$("goal").value})});
 if(!r.ok){const j=await r.json();$("meta").textContent="Failed: "+(j.error||"could not start");$("go").disabled=false;return}
 timer=setInterval(poll,700)};
reset();poll();if(location.search.includes("auto"))$("go").click();
</script></body></html>"""

if __name__ == "__main__":
    main()
