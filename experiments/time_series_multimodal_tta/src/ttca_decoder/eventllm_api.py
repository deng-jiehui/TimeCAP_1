"""One isolated request per window. No shell evaluation of .env or credential logging."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlparse
import hashlib
import json
import sys
import threading
import requests
from ground_reader import metadata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_evidence_client import load_env_file, OpenAICompatibleLLMClient

SEED = 2026
MODEL = "deepseek-v4.1-flash-1017"
OPTIONS = dict(temperature=0, top_p=1, seed=SEED)
SUMMARY = 160
PRED = 1


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


class Reader:
    def __init__(self, out, workers, env, *, model=None, expected_response=None):
        cfg = {}
        if not load_env_file(env, target=cfg):
            raise ValueError("Missing dotenv file")
        if model is None:
            assert cfg["OPENAI_MODEL"] == MODEL
        self.model = model or MODEL
        self.expected_response = expected_response
        c = OpenAICompatibleLLMClient(base_url=cfg["OPENAI_BASE_URL"], model=self.model,
                                      api_key=cfg["OPENAI_API_KEY"])
        self.url = c._chat_url()
        assert urlparse(self.url).scheme == "https"
        self.key = c.api_key
        self.cache = out/"cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.tls = threading.local()
        self.stop = threading.Event()

    def ask(self, prompt, max_tokens):
        if self.stop.is_set():
            return
        payload = dict(model=self.model, messages=[dict(role="user", content=prompt)],
                       max_tokens=max_tokens, thinking={"type":"disabled"}, **OPTIONS)
        key = digest(json.dumps(payload, sort_keys=True))
        path = self.cache/(key+".json")
        if path.exists():
            r = json.loads(path.read_text())
            assert r["key"] == key and r["prompt"] == prompt
            assert not self.expected_response or r["model"] == self.expected_response
            return r
        if not hasattr(self.tls, "session"):
            self.tls.session = requests.Session()
            self.tls.session.trust_env = False
            # This gateway is reachable through the server's HTTPS proxy only.
            # Keep .netrc disabled and preserve direct access to other endpoints.
            if urlparse(self.url).hostname == "x-gateway.makeblock.com":
                self.tls.session.proxies.update(requests.utils.get_environ_proxies(self.url))
        start = monotonic()
        for attempt in range(5):
            if self.stop.is_set():
                return
            try:
                resp = self.tls.session.post(self.url, json=payload, allow_redirects=False,
                    headers={"Authorization":"Bearer "+self.key}, timeout=(8,60))
                if resp.status_code == 200:
                    data = resp.json()
                    if self.expected_response and data.get("model") != self.expected_response:
                        self.stop.set()
                        raise RuntimeError("Unexpected response model for " + key)
                    choice = data["choices"][0]
                    value = choice["message"]["content"] or ""
                    if value.strip() or max_tokens == PRED:
                        r = dict(key=key,prompt=prompt,text=value.strip(),max_tokens=max_tokens,
                                 model=data["model"],finish=choice["finish_reason"],
                                 usage=data.get("usage",{}),attempts=attempt+1,seconds=monotonic()-start)
                        metadata(path,r)
                        return r
                if resp.status_code in (400,401,402,403,404):
                    self.stop.set()
                    raise RuntimeError(f"HTTP {resp.status_code} for {key}")
            except (requests.RequestException, ValueError, KeyError, IndexError):
                pass
            sleep(2**attempt)
        self.stop.set()
        raise RuntimeError(f"retry limit for {key}")

    def many(self, name, prompts, limit):
        start = monotonic()
        unique = list(dict.fromkeys(prompts))
        print(name, len(unique), "unique", flush=True)
        results = {}
        with ThreadPoolExecutor(self.workers) as pool:
            for p,r in zip(unique,pool.map(lambda s:self.ask(s,limit),unique)):
                if r:
                    results[p]=r
                if len(results)%100==0 or len(results)==1:
                    print(name,len(results),round(monotonic()-start,1),flush=True)
        assert len(results)==len(unique)
        print(name,"done",round(monotonic()-start,1),flush=True)
        return [results[s] for s in prompts]

