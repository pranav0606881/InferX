"""Single-prompt completion using an already loaded model."""

from app.transformer import generate_ids, greedy_ids


def stop_ids(model):
    eos = model.generation_config.eos_token_id
    if eos is None:
        return []
    if isinstance(eos, int):
        return [eos]
    return eos


def generate_text(model, tokenizer, prompt, max_new_tokens, *, sampling=None, generator=None,
                  use_cache=False):
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Prompt must be a nonempty string")
    if max_new_tokens < 0:
        raise ValueError("Token limit cannot be negative")

    batch = tokenizer(prompt, return_tensors="pt")
    ids = batch.input_ids.to(model.device)
    mask = batch.attention_mask.to(model.device)
    args = (model, ids, mask, max_new_tokens, stop_ids(model))
    if sampling is None:
        generated = greedy_ids(*args, use_cache=use_cache)
    else:
        generated = generate_ids(*args, sampling=sampling, generator=generator, use_cache=use_cache)
    return tokenizer.decode(generated, skip_special_tokens=True)
