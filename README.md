# specdec — speculative decoding from scratch

Draft model proposes k tokens, target verifies all of them in one forward pass, and modified rejection sampling (Leviathan et al. 2023) keeps the output distribution **exactly** equal to the target model's.

**Results page:** https://huggingface.co/spaces/anubhav844/specdec-results

## Results (real runs, Kaggle 2x T4, fp16)

Draft: Qwen2.5-0.5B-Instruct. Speedup is tokens/sec vs plain decoding of the same target.

| Target | Setup | Best K | Speedup | Acceptance |
|---|---|---|---|---|
| Qwen2.5-3B | no KV cache | 2 | 1.04x | 70% |
| Qwen2.5-3B | KV cache | 2 | 0.96x | 66% |
| Qwen2.5-7B | KV cache | 1 | **1.07x** | 73% |

With a 3B target the 0.5B draft is almost as slow per step as the target, so drafting costs about as much as it saves. With a 7B target, one verification pass is much more expensive than a draft step, so speculation wins by a small margin. Gains shrink as K grows because acceptance falls, so the extra drafted tokens are increasingly wasted.

Small sample: treat differences of a few percent as indicative, not proven. See `results/benchmarks.json` and `space/index.html`.

<img src="https://github.com/user-attachments/assets/0cf80a73-4915-4710-8750-db8b91a810ae" width="700" alt="Speedup vs speculation depth K">
<img src="https://github.com/user-attachments/assets/3bc717c4-4127-4895-82c2-8515ee73daca" width="700" alt="Full benchmark table">

## Live visualizer

Green tokens are draft guesses the target accepted. Orange are tokens the target resampled, blue are bonus tokens, and struck-through red are rejected drafts.

<img src="https://github.com/user-attachments/assets/eb15d243-347d-41e6-9946-10354997d48b" width="800" alt="Token-level view">

A 200-token run at K=1 measured 1.08x speedup at 76% acceptance. The cost model predicted 1.20x, and the gap comes mostly from the fixed prompt-processing cost.

<img src="https://github.com/user-attachments/assets/5e5bf5c6-524c-4c20-b121-266e5ce08993" width="800" alt="Time per round, acceptance by position, predicted vs measured">

## Project layout

- `specdec/core.py` — the algorithm (model-agnostic, protocol-based)
- `specdec/stubs.py` — deterministic toy models for tests (no GPU)
- `specdec/hf_models.py` — real Hugging Face models (Kaggle GPU)
- `specdec/server.py` — live UI server
- `tests/` — statistical tests: output distribution == target distribution
- `benchmark.py` — sweep k, record tokens/sec, acceptance rate, tokens/round

```bash
python -m unittest discover -s tests -t .        # ~2 min, CPU only, needs numpy
python benchmark.py --draft <small> --target <large>   # needs GPU + transformers
```

Status: core, tests, benchmark and UI are all verified on real models (Qwen2.5-0.5B drafting for 3B and 7B targets on 2x Tesla T4).

## Run the UI

```bash
# stub models, any machine -> http://127.0.0.1:8000
python -m specdec.server

# real models, needs GPU
python -m specdec.server --draft Qwen/Qwen2.5-0.5B-Instruct --target Qwen/Qwen2.5-7B-Instruct --split-target
```

Stub-mode timings are not meaningful; only real-model runs give honest metrics.

## Method

Qwen2.5-0.5B-Instruct drafts, Qwen2.5-3B/7B-Instruct verifies, temperature 0.7, 3 plain-text prompts per setting, one run per K, baseline = average of two K=0 runs. Benchmarks used plain-text prompts without the chat format. The live UI uses the chat format and stops at end-of-sequence. The sampling is unit-tested to preserve the target's distribution.
