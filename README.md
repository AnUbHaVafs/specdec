# specdec — speculative decoding from scratch

Draft model proposes k tokens, target verifies all of them in one forward pass,
modified rejection sampling (Leviathan et al. 2023) keeps the output distribution
**exactly** equal to the target model's.

- `specdec/core.py` — the algorithm (model-agnostic, protocol-based)
- `specdec/stubs.py` — deterministic toy models for tests (no GPU)
- `specdec/hf_models.py` — real Hugging Face models (Kaggle GPU)
- `tests/` — statistical tests: output distribution == target distribution
- `benchmark.py` — sweep k, record tokens/sec, acceptance rate, tokens/round

```
python -m unittest discover -s tests -t .        # ~2 min, CPU only, needs numpy
python benchmark.py --draft <small> --target <large>   # needs GPU + transformers
```

Status: core + tests verified. `hf_models.py` and `benchmark.py` are written but not yet run on real models.

## Run the UI
    python -m specdec.server                       # stub models, any machine → http://127.0.0.1:8000
    python -m specdec.server --draft Qwen/Qwen2.5-0.5B-Instruct --target Qwen/Qwen2.5-3B-Instruct   # real, GPU
Stub-mode timings are not meaningful; only real-model runs give honest metrics.
