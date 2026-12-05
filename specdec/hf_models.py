"""Real models via Hugging Face transformers (run on Kaggle GPU).

Simple version: no KV cache reuse, so each call re-encodes the context. This is
correct but slower than production engines; adding KV cache is the next milestone.
Draft and target MUST share a tokenizer (e.g. both Qwen2.5) and the same temperature.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class HFLM:
    def __init__(self, name: str, device: str = "cuda", dtype=torch.float16, temperature: float = 1.0):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device).eval()
        self.device, self.temperature = device, temperature

    @torch.inference_mode()
    def _last_probs(self, ids: Sequence[int], n: int) -> np.ndarray:
        x = torch.tensor([list(ids)], device=self.device)
        logits = self.model(x).logits[0, -n:].float() / self.temperature
        return torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)

    # DraftModel protocol
    def next_probs(self, context: Sequence[int]) -> np.ndarray:
        return self._last_probs(context, 1)[0]

    # TargetModel protocol: one forward pass scores all k+1 positions
    def verify_probs(self, context: Sequence[int], drafts: Sequence[int]) -> np.ndarray:
        return self._last_probs(list(context) + list(drafts), len(drafts) + 1)
