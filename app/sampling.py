"""Next-token selection for a single vocabulary vector."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


def probabilities(logits, sampling):
    """Return probabilities in original token ID order."""
    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("Expected a nonempty vocabulary vector")
    if sampling.temperature == 0:
        result = torch.zeros_like(logits, dtype=torch.float32)
        result[logits.argmax()] = 1
        return result

    scores = logits.float()
    scores = (scores - scores.max()) / sampling.temperature
    if 0 < sampling.top_k < scores.numel():
        values, ids = scores.topk(sampling.top_k)
        scores = torch.full_like(scores, -torch.inf).scatter_(0, ids, values)

    if sampling.top_p < 1:
        values, ids = scores.sort(descending=True)
        cumulative = values.softmax(dim=0).cumsum(dim=0)
        # Keep the token that first reaches the threshold.
        remove = ids[1:][cumulative[:-1] >= sampling.top_p]
        scores[remove] = -torch.inf
    return scores.softmax(dim=0)


def select_token(logits, sampling=None, generator=None):
    if sampling is None or sampling.temperature == 0:
        return logits.argmax().item()
    weights = probabilities(logits, sampling)
    return torch.multinomial(weights, 1, generator=generator).item()
