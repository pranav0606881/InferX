import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.tokenizer import SimpleTokenizer
def test_build_vocab():
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab("hello world hello")
    assert tokenizer.vocab == {
        "hello": 0,
        "world": 1
    }
def test_encode():
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab("hello world")

    assert tokenizer.encode("hello world") == [0, 1]

def test_decode():
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab("hello world")

    assert tokenizer.decode([0, 1]) == "hello world"


def test_unknown_word():
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab("hello world")

    with pytest.raises(ValueError):
        tokenizer.encode("hello inferx")


def test_unknown_token_id():
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab("hello world")

    with pytest.raises(ValueError):
        tokenizer.decode([100])
