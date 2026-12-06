import pytest

from ai_model.tokenizer.bpe import BPETokenizer

TEXT = ("the cat sat on the mat. the cat ate the rat. " * 30) + "User: hi\nPavanGPT: hello!\n"


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer.train(TEXT, vocab_size=300)


@pytest.mark.parametrize("sample", [
    "hello world", "the cat sat on the mat.", "  leading and trailing  ", "line1\nline2\n\nline3",
    "numbers 12345 and symbols !@#$%", "unicode: café ñ 日本語 తెలుగు 🙂", "",
])
def test_round_trip(tok, sample):
    assert tok.decode(tok.encode(sample)) == sample


def test_vocab_size_and_merges_compress(tok):
    assert 256 + 2 < tok.vocab_size <= 300  # corpus is tiny, so merges may run out before 300
    assert len(tok.encode("the cat sat on the mat.")) < len("the cat sat on the mat.".encode())


def test_special_tokens(tok):
    ids = tok.encode("hi<|endoftext|>there")
    assert tok.eos_id in ids
    assert tok.decode(ids) == "hi<|endoftext|>there"
    assert tok.decode(ids, skip_special=True) == "hithere"
    assert tok.encode("x", add_eos=True)[-1] == tok.eos_id
    assert tok.eos_id < tok.vocab_size and tok.pad_id < tok.vocab_size


def test_save_load_identical(tok, tmp_path):
    tok.save(tmp_path / "t.json")
    loaded = BPETokenizer.load(tmp_path / "t.json")
    assert loaded.merges == tok.merges
    assert loaded.encode(TEXT) == tok.encode(TEXT)


def test_vocab_size_too_small_rejected():
    with pytest.raises(ValueError):
        BPETokenizer.train("abc", vocab_size=100)


def test_tiny_corpus_stops_early():
    small = BPETokenizer.train("ab", vocab_size=500)
    assert small.vocab_size < 500
    assert small.decode(small.encode("ab ab")) == "ab ab"
