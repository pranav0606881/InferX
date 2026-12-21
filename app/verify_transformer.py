"""Run the Phase 5 checkpoint against the locally loaded Hugging Face model."""

import torch
from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

from app.sampling import Sampling, probabilities

from app.model_loader import ModelLoader
from app.paged_cache import PagedPool
from app.transformer import cached_logits, forward_logits, generate_ids, greedy_ids, last_logits, rotary_tables


@torch.inference_mode()
def verify_cache(model, batch, stops, generated):
    ids = batch.input_ids
    cache = None
    errors = []
    for token in generated:
        full = forward_logits(model, ids, torch.ones_like(ids))[:, -1:]
        step, cache = cached_logits(model, ids if cache is None else ids[:, -1:], cache)
        torch.testing.assert_close(step, full, atol=1e-3, rtol=1e-4)
        errors.append((step - full).abs().max().item())
        ids = torch.cat((ids, ids.new_tensor([[token]])), dim=1)
    size = sum(t.numel() * t.element_size() for pair in cache for t in pair)
    print("Cache max logit error", max(errors), "KV bytes", size, "positions", cache[0][0].shape[2])
    args = (model, batch.input_ids, batch.attention_mask, 4, stops)
    if greedy_ids(*args, use_cache=True) != generated:
        raise AssertionError("Cached greedy IDs differ")
    pool = PagedPool(model, 4, 2)
    if greedy_ids(*args, use_cache=pool) != generated:
        raise AssertionError("Paged greedy IDs differ")
    dense = None
    ids = batch.input_ids
    with pool.request() as pages:
        for token in generated:
            reference, dense = cached_logits(model, ids, dense)
            actual, _ = cached_logits(model, ids, pages)
            torch.testing.assert_close(actual, reference)
            print("Paged vs dense max error", (actual - reference).abs().max().item())
            ids = ids.new_tensor([[token]])
    draws = []
    for cached in (False, True, pool):
        rng = torch.Generator(device=model.device).manual_seed(7)
        draws.append(generate_ids(*args, sampling=Sampling(0.8, 40, 0.9),
                                  generator=rng, use_cache=cached))
    if not draws[0] == draws[1] == draws[2]:
        raise AssertionError(f"Seeded IDs differ: {draws}")
    print("Verified seeded IDs", draws[0])


@torch.inference_mode()
def verify(loader):
    model, tokenizer = loader.model, loader.tokenizer
    prompt = "The capital of France is"
    for prompts in [[prompt], ["Hello", "Hello InferX!"]]:
        batch = tokenizer(prompts, padding=True, return_tensors="pt").to(model.device)
        ids, mask = batch.input_ids, batch.attention_mask
        positions = (mask.cumsum(1) - 1).clamp_min(0)
        config = model.config
        tables = rotary_tables(positions, config.hidden_size // config.num_attention_heads,
                               config.rope_parameters["rope_theta"], model.dtype)
        reference = model.model.rotary_emb(model.model.embed_tokens(ids), positions)
        for actual, expected in zip(tables, reference):
            torch.testing.assert_close(actual[:, 0], expected)
        logits = forward_logits(model, ids, mask)
        expected = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                         use_cache=False).logits
        valid = mask.bool()
        error = (logits[valid] - expected[valid]).abs()
        print("Logits", logits.shape, "max error", error.max().item(), flush=True)
        torch.testing.assert_close(logits[valid], expected[valid], atol=1e-3, rtol=1e-4)
        predicted = last_logits(logits, mask).argmax(-1)
        torch.testing.assert_close(predicted, last_logits(expected, mask).argmax(-1))
        if len(prompts) == 1:
            scores = last_logits(logits, mask).float()
            actual = probabilities(scores[0], Sampling(0.8, 40, 0.9))
            for warper in (TemperatureLogitsWarper(0.8), TopKLogitsWarper(40),
                           TopPLogitsWarper(0.9)):
                scores = warper(ids, scores)
            target = scores[0].softmax(dim=0)
            torch.testing.assert_close(actual, target, atol=1e-6, rtol=1e-5)
            print("Sampling probability max error", (actual - target).abs().max().item())

    batch = tokenizer(prompt, return_tensors="pt").to(model.device)
    eos = model.generation_config.eos_token_id
    stops = [eos] if isinstance(eos, int) else eos
    generated = greedy_ids(model, batch.input_ids, batch.attention_mask, 4, stops)
    verify_cache(model, batch, stops, generated)
    # Compare raw argmax with no checkpoint-specific sampling or repetition penalties.
    reference = model.generate(
        **batch, max_new_tokens=4, do_sample=False, use_cache=False,
        repetition_penalty=1.0, temperature=1.0, top_p=1.0, top_k=50,
    )
    if generated != reference[0, batch.input_ids.shape[1]:].tolist():
        raise AssertionError(f"Greedy mismatch: {generated} vs {reference.tolist()}")
    print("Verified", len(model.model.layers), "layers and greedy IDs", generated,
          repr(tokenizer.decode(generated)))


if __name__ == "__main__":
    loader = ModelLoader()
    if not loader.load_model():
        raise SystemExit(1)
    verify(loader)
