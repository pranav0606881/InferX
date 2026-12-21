from app.generation import generate_text
from app.model_loader import ModelLoader


def main():
    loader = ModelLoader()
    if not loader.load_model():
        raise SystemExit(1)

    prompt = "The capital of France is"
    output = generate_text(loader.model, loader.tokenizer, prompt, max_new_tokens=4)
    print("Prompt:", prompt)
    print("Generated:", repr(output))
    print("Complete:", prompt + output)


if __name__ == "__main__":
    main()
