import argparse

import torch

from app.paged_cache import PagedPool
from app.prefix_cache import PrefixPool
from app.generation import generate_text
from app.sampling import Sampling
from app.model_loader import ModelLoader


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prefix", action="store_true", help="Run cold and warm prefix requests")
    modes.add_argument("--paged", action="store_true", help="Use fixed-size KV blocks")
    parser.add_argument("--blocks", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=16)
    modes.add_argument("--no-cache", action="store_true", help="Recompute the entire prefix")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 selects greedy decoding")
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--precision", choices=("fp32", "int8"), default="fp32")
    args = parser.parse_args()
    sampling = Sampling(args.temperature, args.top_k, args.top_p)
    loader = ModelLoader(precision=args.precision)
    if not loader.load_model():
        raise SystemExit(1)

    prompt = args.prompt
    generator = None
    if args.seed is not None:
        generator = torch.Generator(device=loader.model.device).manual_seed(args.seed)
    cache = PagedPool(loader.model, args.blocks, args.block_size) if args.paged else not args.no_cache
    if args.prefix:
        cache = PrefixPool(loader.model, args.blocks, args.block_size)
        generate_text(loader.model, loader.tokenizer, prompt, 1, use_cache=cache)
    output = generate_text(loader.model, loader.tokenizer, prompt, args.max_new_tokens,
                           sampling=sampling, generator=generator, use_cache=cache)
    print("Prompt:", prompt)
    if args.prefix:
        print("Reused prompt tokens:", cache.last_reused)
    print("Generated:", repr(output))
    print("Complete:", prompt + output)


if __name__ == "__main__":
    main()
