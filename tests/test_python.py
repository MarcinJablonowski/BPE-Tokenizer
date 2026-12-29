import numpy as np
import pytest
from bpe_tokenizer import BPETokenizer


CORPUS = (
    "The quick brown fox jumps over the lazy dog. "
    "Byte Pair Encoding builds subword vocabularies efficiently.\n"
    "Polish sample: Zażółć gęślą jaźń. Numbers: 12345 + 67890 = 80235.\n"
) * 8


def test_train_and_roundtrip():
    tok = BPETokenizer()
    tok.train(CORPUS, 350)
    assert tok.get_vocab_size() >= 256

    samples = [
        "The quick brown fox jumps over the lazy dog.",
        "Zażółć gęślą jaźń!",
        "Line 1\n  Line 2\tEnd.",
        "",
    ]
    for s in samples:
        ids = tok.encode(s)
        assert tok.decode(ids) == s


def test_special_tokens():
    tok = BPETokenizer()
    tok.train(CORPUS, 320)
    tok.add_special_token("<|endoftext|>")
    tok.add_special_token("<pad>")

    text = "Hello<|endoftext|>World<pad>"
    ids_special = tok.encode(text, allowed_special=True)
    ids_literal = tok.encode(text, allowed_special=False)

    assert tok.decode(ids_special) == text
    assert tok.decode(ids_literal) == text
    assert len(ids_literal) >= len(ids_special)


def test_encode_np_zero_copy_contract():
    tok = BPETokenizer()
    tok.train(CORPUS, 320)

    text = "Subword tokenization with NumPy output."
    arr = tok.encode_np(text)
    ids = tok.encode(text)

    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.int32
    assert arr.ndim == 1
    assert arr.tolist() == ids


def test_encode_batch_matches_single():
    tok = BPETokenizer()
    tok.train(CORPUS, 320)

    batch = [f"Sample sentence number {i} with Zażółć." for i in range(64)]
    batched = tok.encode_batch(batch)
    singles = [tok.encode(s) for s in batch]

    assert batched == singles


def test_save_and_load(tmp_path):
    tok = BPETokenizer()
    tok.train(CORPUS, 320)
    tok.add_special_token("<|eos|>")

    model_file = tmp_path / "model.tok"
    assert tok.save(str(model_file))

    loaded = BPETokenizer()
    assert loaded.load(str(model_file))
    assert loaded.get_vocab_size() == tok.get_vocab_size()

    text = "Verify binary serialization.<|eos|>"
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def test_train_from_file(tmp_path):
    corpus_file = tmp_path / "corpus.txt"
    corpus_file.write_text(CORPUS, encoding="utf-8")

    tok_mem = BPETokenizer()
    tok_mem.train(CORPUS, 320)

    tok_file = BPETokenizer()
    assert tok_file.train_from_file(str(corpus_file), 320, chunk_bytes=4096)
    assert tok_file.get_vocab_size() == tok_mem.get_vocab_size()

    sample = "Byte Pair Encoding builds subword vocabularies efficiently."
    assert tok_file.decode(tok_file.encode(sample)) == sample


def test_min_frequency_and_long_word():
    tok = BPETokenizer()
    tok.train(CORPUS, 350, min_frequency=4)
    assert tok.get_vocab_size() >= 256

    long_word = ("abcdefghij" * 40) + ("XYZ" * 30)
    ids = tok.encode(long_word)
    assert tok.decode(ids) == long_word

    tok_high = BPETokenizer()
    tok_high.train("alpha beta gamma", 300, min_frequency=10)
    assert tok_high.get_vocab_size() == 256


