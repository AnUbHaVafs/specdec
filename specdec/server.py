"""Zero-dependency server: serves the UI and streams speculative-decoding rounds (SSE).
    python -m specdec.server                      # stub models, runs anywhere
    python -m specdec.server --draft A --target B # real HF models (GPU)
Only allowlisted models can be loaded; one run at a time; token cap enforced."""
import argparse, json, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
from specdec.core import speculative_step
from specdec.stubs import StubDraft, StubTarget

INDEX = os.path.join(os.path.dirname(__file__), "..", "web", "index.html")
CFG = {"draft": ["stub-draft"], "target": ["stub-target"], "max_tokens": 256}
LOCK, CACHE = threading.Lock(), {}

def load(role, name):
    if name.startswith("stub"):
        return (StubDraft if role == "draft" else StubTarget)(50)
    if name not in CACHE.get(role, {}):
        from specdec.hf_models import HFLM
        CACHE[role] = {name: HFLM(name)}          # keep one model per role in memory
    return CACHE[role][name]

def run(q):
    if q["draft"] not in CFG["draft"] or q["target"] not in CFG["target"]:
        raise ValueError("model not allowlisted")
    k, n, temp = max(0, min(int(q["k"]), 8)), min(int(q["max_tokens"]), CFG["max_tokens"]), float(q["temperature"])
    d, t = load("draft", q["draft"]), load("target", q["target"])
    for m in (d, t):
        if hasattr(m, "temperature"): m.temperature = temp
    tok = getattr(t, "tokenizer", None)
    ids = tok(q["prompt"])["input_ids"] if tok else [ord(c) % 50 for c in q["prompt"]] or [0]
    dec = (lambda i: tok.decode([i])) if tok else (lambda i: f"t{i} ")
    for mode, kk in [("speculative", k)] + ([("baseline", 0)] if q.get("baseline") == "1" else []):
        rng, out, r, acc, drf = np.random.default_rng(0), [], 0, 0, 0
        t0 = time.perf_counter()
        while len(out) < n:
            new, s = speculative_step(d, t, ids + out, kk, rng)
            r, acc, drf, out = r + 1, acc + s.accepted, drf + s.k, out + new
            yield dict(ev="round", mode=mode, round=r, drafts=[dec(x) for x in s.drafts], accepted=s.accepted,
                       bonus=s.bonus, emitted=[dec(x) for x in new], draft_ms=s.draft_ms, verify_ms=s.verify_ms)
        secs = time.perf_counter() - t0
        yield dict(ev="done", mode=mode, tokens=len(out), seconds=secs, tok_per_s=len(out) / secs,
                   acceptance=acc / drf if drf else None, tokens_per_round=len(out) / r)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, body, ctype):
        self.send_response(200); self.send_header("Content-Type", ctype); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        u = urlparse(self.path); q = {a: b[0] for a, b in parse_qs(u.query).items()}
        if u.path == "/api/config": return self._send(json.dumps(CFG).encode(), "application/json")
        if u.path != "/api/run": return self._send(open(INDEX, "rb").read(), "text/html; charset=utf-8")
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.end_headers()
        try:
            with LOCK:
                for e in run(q):
                    self.wfile.write(f"data: {json.dumps(e)}\n\n".encode()); self.wfile.flush()
        except Exception as ex:
            self.wfile.write(f"data: {json.dumps(dict(ev='error', msg=str(ex)))}\n\n".encode())

def make_server(host="127.0.0.1", port=8000): return ThreadingHTTPServer((host, port), H)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", nargs="+"); ap.add_argument("--target", nargs="+")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.draft: CFG["draft"] = a.draft
    if a.target: CFG["target"] = a.target
    print(f"open http://{a.host}:{a.port}"); make_server(a.host, a.port).serve_forever()
