"""Single-prompt greedy completion using an already loaded model."""

from app.transformer import greedy_ids


def stop_ids(model):
    eos = model.generation_config.eos_token_id
    if eos is None:
        return []
    if isinstance(eos, int):
        return [eos]
    return eos


def generate_text(model, tokenizer, prompt, max_new_tokens):
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Prompt must be a nonempty string")
    if max_new_tokens < 0:
        raise ValueError("Token limit cannot be negative")

    batch = tokenizer(prompt, return_tensors="pt")
    ids = batch.input_ids.to(model.device)
    mask = batch.attention_mask.to(model.device)
    generated = greedy_ids(model, ids, mask, max_new_tokens, stop_ids(model))
    return tokenizer.decode(generated, skip_special_tokens=True)
