"""Run the Phase 5 checkpoint against the locally loaded Hugging Face model."""

import torch
from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

from app.sampling import Sampling, probabilities

from app.model_loader import ModelLoader
from app.transformer import forward_logits, greedy_ids, last_logits, rotary_tables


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
