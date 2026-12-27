"""Create a disposable, untrained Qwen cache for CI integration checks."""
from pathlib import Path

import torch
from transformers import Qwen2Tokenizer, Qwen2Config, Qwen2ForCausalLM


def main():
    root = Path("build/model-cache")
    root.mkdir(parents=True, exist_ok=False)
    revision = "a" * 40
    snapshot = root / "snapshots" / revision
    torch.manual_seed(7)
    vocab = {letter: i for i, letter in enumerate("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")}
    vocab["<|endoftext|>"] = len(vocab)
    config = Qwen2Config(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=512,
                         bos_token_id=1, eos_token_id=None)
    Qwen2ForCausalLM(config).save_pretrained(snapshot)
    tokenizer = Qwen2Tokenizer(vocab=vocab, merges=[])
    tokenizer.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}"
    tokenizer.save_pretrained(snapshot)
    (root / "refs").mkdir()
    (root / "refs/main").write_text(revision)


if __name__ == "__main__":
    main()
