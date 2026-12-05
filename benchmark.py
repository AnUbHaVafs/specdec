"""Sweep speculation depth k and record real timings. Usage (Kaggle):
    python benchmark.py --draft Qwen/Qwen2.5-0.5B-Instruct --target Qwen/Qwen2.5-3B-Instruct
k=0 is the plain autoregressive baseline (target only)."""
import argparse, json, time

from specdec.core import generate
from specdec.hf_models import HFLM

PROMPTS = ["Explain what a KV cache is in one paragraph.",
           "Write a Python function that checks if a number is prime.",
           "Why is the sky blue?"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", required=True); ap.add_argument("--target", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 2, 3, 4, 6])
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", default="results.json"); ap.add_argument("--no-cache", action="store_true"); ap.add_argument("--split-target", action="store_true")
    a = ap.parse_args()

    draft = HFLM(a.draft, temperature=a.temperature, use_cache=not a.no_cache)
    target = HFLM(a.target, temperature=a.temperature, use_cache=not a.no_cache, split=a.split_target)
    assert draft.tokenizer.get_vocab() == target.tokenizer.get_vocab(), "tokenizers differ"
    tok = target.tokenizer

    rows = []
    for k in a.ks:
        toks = secs = acc = tpr = 0.0
        for i, p in enumerate(PROMPTS):
            ids = tok(p)["input_ids"]
            t0 = time.perf_counter()
            r = generate(draft, target, ids, a.new_tokens, k, seed=i, eos_id=tok.eos_token_id)
            secs += time.perf_counter() - t0
            toks += len(r.tokens); acc += r.acceptance_rate; tpr += r.tokens_per_round
        n = len(PROMPTS)
        rows.append(dict(k=k, tok_per_s=toks / secs, acceptance=acc / n, tokens_per_round=tpr / n))
        print(rows[-1])
    json.dump(dict(draft=a.draft, target=a.target, temperature=a.temperature, results=rows),
              open(a.out, "w"), indent=2)

if __name__ == "__main__":
    main()
