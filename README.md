# specdec — speculative decoding from scratch

Draft model proposes k tokens, target verifies all of them in one forward pass, and modified rejection sampling (Leviathan et al. 2023) keeps the output distribution **exactly** equal to the target model's.

Results page: https://huggingface.co/spaces/anubhav844/specdec-results

<img width="1920" height="868" alt="ui-tokens" src="https://github.com/user-attachments/assets/eb15d243-347d-41e6-9946-10354997d48b" />
<img width="1920" height="868" alt="ui-analysis" src="https://github.com/user-attachments/assets/5e5bf5c6-524c-4c20-b121-266e5ce08993" />
<img width="1181" height="802" alt="Screenshot 2026-12-06 015048" src="https://github.com/user-attachments/assets/0cf80a73-4915-4710-8750-db8b91a810ae" />
<img width="1011" height="773" alt="Screenshot 2026-12-06 015053" src="https://github.com/user-attachments/assets/3bc717c4-4127-4895-82c2-8515ee73daca" />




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

## Results (real runs, Kaggle 2x T4, fp16)

Draft: Qwen2.5-0.5B-Instruct. Speedup is tokens/sec vs plain decoding of the target. See `results/benchmarks.json` and `space/index.html`.

| Target | Best K | Speedup | Acceptance |
|---|---|---|---|
| Qwen2.5-3B | 2 | 0.96x (KV cache) | 66% |
| Qwen2.5-7B | 1 | **1.07x** | 73% |

A 0.5B draft is too slow relative to a 3B target for speculation to pay off; with a 7B target it does. Speedup falls as K grows because drafting time grows faster than the accepted tokens per round.

Method note: benchmarks used plain-text prompts without the chat format. The live UI uses the chat format and stops at end-of-sequence; a 200-token run at K=1 measured 1.08x with 76% acceptance, consistent with the benchmark.
