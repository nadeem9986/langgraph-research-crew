"""One tiny OpenAI-compatible chat client. Pick a free provider with env vars.

  LLM_PROVIDER=groq      needs GROQ_API_KEY      (free tier, console.groq.com)
  LLM_PROVIDER=gemini    needs GEMINI_API_KEY    (free tier, aistudio.google.com)
  LLM_PROVIDER=ollama    local, no key           (ollama serve + ollama pull qwen2.5:3b)
  LLM_PROVIDER=pollinations  no key, public free endpoint, quality and uptime vary, do not send private data
Override with LLM_BASE_URL, LLM_API_KEY, LLM_MODEL. Free-tier limits change, check the provider's page."""
import hashlib, json, os, re, time
from openai import OpenAI, APIStatusError

PRESETS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.0-flash"),
    "ollama": ("http://localhost:11434/v1", None, "qwen2.5:3b"),
    "pollinations": ("https://text.pollinations.ai/openai", None, "openai"),
}

def _conf():
    p = os.getenv("LLM_PROVIDER", "pollinations")
    base, keyvar, model = PRESETS[p]
    key = os.getenv("LLM_API_KEY") or (os.getenv(keyvar) if keyvar else "none")
    if not key: raise RuntimeError(f"Set {keyvar} (or LLM_API_KEY) for provider {p}")
    return os.getenv("LLM_BASE_URL", base), key, os.getenv("LLM_MODEL", model)

def chat(messages, temperature=0.0, max_tokens=600, retries=4):
    """Retries on 429/402 rate limits (waits the time the provider asks for). Set LLM_CACHE=dir to cache replies on disk,
    which makes reruns free and repeatable."""
    base, key, model = _conf()
    cdir = os.getenv("LLM_CACHE")
    ck = hashlib.sha256(json.dumps([base, model, messages, temperature], sort_keys=True).encode()).hexdigest()
    if cdir:
        os.makedirs(cdir, exist_ok=True)
        if os.path.exists(f"{cdir}/{ck}.txt"): return open(f"{cdir}/{ck}.txt").read()
    client = OpenAI(base_url=base, api_key=key, timeout=60, max_retries=0)
    for attempt in range(retries + 1):
        try:
            r = client.chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
            out = (r.choices[0].message.content or "").strip()
            if cdir: open(f"{cdir}/{ck}.txt", "w").write(out)
            return out
        except APIStatusError as e:
            if e.status_code not in (402, 429) or attempt == retries: raise
            m = re.search(r"after (\d+)s", str(e)); time.sleep(int(m.group(1)) + 2 if m else 10 * (attempt + 1))
