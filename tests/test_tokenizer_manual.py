import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tokenizer import SimpleTokenizer

tokenizer = SimpleTokenizer()

tokenizer.build_vocab("hello world hello inferx")

encoded = tokenizer.encode("hello inferx")
decoded = tokenizer.decode(encoded)

print("Vocabulary:", tokenizer.vocab)
print("Encoded:", encoded)
print("Decoded:", decoded)
