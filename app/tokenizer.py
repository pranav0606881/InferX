from typing import Dict, Iterable, List


class SimpleTokeniser:
    def __init__(self) -> None:
        self.vocab: Dict[str, int] = {}
        self.reverse_vocab: Dict[int, str] = {}

    def build_vocab(self, text: str) -> None:
        words = text.lower().split()
        for word in words:
            if word not in self.vocab:
                token_id = len(self.vocab)
                self.vocab[word] = token_id
                self.reverse_vocab[token_id] = word

    def encode(self, text: str) -> List[int]:
        words = text.lower().split()
        tokens: List[int] = []
        for word in words:
            if word not in self.vocab:
                raise ValueError(f"Unknown token: {word}")
            tokens.append(self.vocab[word])
        return tokens

    def decode(self, token_ids: Iterable[int]) -> str:
        words: List[str] = []
        for token_id in token_ids:
            if token_id not in self.reverse_vocab:
                raise ValueError(f"Unknown token ID: {token_id}")
            words.append(self.reverse_vocab[token_id])
        return " ".join(words)


# Correctly-spelled compatibility name used by the manual test.
SimpleTokenizer = SimpleTokeniser
