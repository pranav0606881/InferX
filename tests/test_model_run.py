import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.model_loader import ModelLoader


def main():
    loader = ModelLoader()
    success = loader.load_model()
    if success:
        print("\n========== MODEL INFORMATION ==========")
        print("Model:", loader.model_name)
        print("Loaded:", loader.is_loaded())
        print("Device:", loader.device)
        print("Parameters:", sum(p.numel() for p in loader.model.parameters()))
        print("Vocabulary size:", len(loader.tokenizer))
        print("=======================================")
    else:
        print("Model could not be loaded.")


if __name__ == "__main__":
    main()