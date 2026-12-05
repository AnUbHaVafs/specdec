"""Real models via Hugging Face transformers (run on Kaggle GPU).
KV cache: reuse the longest common prefix of the previous call, crop the cache to it,
and feed only the new tokens. use_cache=False gives the slow baseline for comparison.
Draft and target MUST share a tokenizer and temperature."""
from __future__ import annotations

from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


class HFLM:
    def __init__(self, name: str, device: str = "cuda", dtype=torch.float16,
                 temperature: float = 1.0, use_cache: bool = True, split: bool = False):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        kw = dict(device_map="auto") if split else {}
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kw).eval()
        if not split: self.model = self.model.to(device)
        self.vocab = len(self.tokenizer)
        self.device, self.temperature, self.use_cache = (self.model.device if split else device), temperature, use_cache
        self.cache, self.cached = None, []

    @torch.inference_mode()
    def _last_probs(self, ids: Sequence[int], n: int):
        ids = list(ids)
        start = 0
        if self.use_cache and self.cache is not None:
            m = min(len(self.cached), len(ids))
            while start < m and self.cached[start] == ids[start]:
                start += 1
            start = min(start, len(ids) - n)       # always feed at least n tokens
            remove = len(self.cached) - start
            if start > 0 and remove > 0:
                self.cache.crop(-remove)            # negative = remove that many tokens
        if start == 0:
            self.cache = DynamicCache() if self.use_cache else None
        x = torch.tensor([ids[start:]], device=self.device)
        out = self.model(x, past_key_values=self.cache, use_cache=self.use_cache)
        self.cached = ids
        logits = out.logits[0, -n:, :self.vocab].double() / self.temperature
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def next_probs(self, context: Sequence[int]):
        return self._last_probs(context, 1)[0]

    def verify_probs(self, context: Sequence[int], drafts: Sequence[int]):
        return self._last_probs(list(context) + list(drafts), len(drafts) + 1)
