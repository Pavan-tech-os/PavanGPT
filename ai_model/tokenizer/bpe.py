"""Byte-level BPE tokenizer written from scratch (no external tokenizer library).

Vocabulary layout:
    ids 0..255                 -> raw bytes
    ids 256..256+M-1           -> learned merges (M = number of merges)
    ids 256+M ..               -> special tokens (<|endoftext|>, <|pad|>)

Because it works on bytes, any Unicode text can be encoded and decoded losslessly.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# Split text into "words" before merging so merges never cross word boundaries.
PRETOKENIZE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)

EOS_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"
DEFAULT_SPECIAL_TOKENS = [EOS_TOKEN, PAD_TOKEN]


def _merge_word(ids, pair, new_id):
    """Replace every occurrence of `pair` in the id list with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges=None, special_tokens=None):
        self.merges = [tuple(m) for m in (merges or [])]
        self.special_tokens = list(special_tokens or DEFAULT_SPECIAL_TOKENS)
        self._build_tables()

    # ------------------------------------------------------------------ vocabulary
    def _build_tables(self):
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        # id -> bytes
        self.vocab = {i: bytes([i]) for i in range(256)}
        for rank, (a, b) in enumerate(self.merges):
            self.vocab[256 + rank] = self.vocab[a] + self.vocab[b]
        base = 256 + len(self.merges)
        self.special_to_id = {tok: base + i for i, tok in enumerate(self.special_tokens)}
        self.id_to_special = {i: tok for tok, i in self.special_to_id.items()}
        self._cache = {}
        self._special_split = re.compile(
            "(" + "|".join(re.escape(t) for t in self.special_tokens) + ")"
        )

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def eos_id(self) -> int:
        return self.special_to_id[EOS_TOKEN]

    @property
    def pad_id(self) -> int:
        return self.special_to_id[PAD_TOKEN]

    # --------------------------------------------------------------------- training
    @classmethod
    def train(cls, text: str, vocab_size: int, verbose: bool = False) -> "BPETokenizer":
        """Learn merges from `text` until the vocabulary reaches `vocab_size`."""
        num_merges = vocab_size - 256 - len(DEFAULT_SPECIAL_TOKENS)
        if num_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(DEFAULT_SPECIAL_TOKENS)}")
        for tok in DEFAULT_SPECIAL_TOKENS:  # special tokens are never learned from text
            text = text.replace(tok, "\n")

        word_counts = Counter(PRETOKENIZE.findall(text))
        words = [list(w.encode("utf-8")) for w in word_counts]
        freqs = list(word_counts.values())

        pair_counts = Counter()
        pair_to_words = defaultdict(set)
        for idx, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freqs[idx]
                pair_to_words[pair].add(idx)

        merges = []
        for step in range(num_merges):
            if not pair_counts:
                break  # nothing left to merge (tiny corpus)
            best = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            new_id = 256 + len(merges)
            merges.append(best)
            for idx in list(pair_to_words[best]):
                word = words[idx]
                # remove this word's old pair counts, merge, then add the new ones
                for pair in zip(word, word[1:]):
                    pair_counts[pair] -= freqs[idx]
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                word = _merge_word(word, best, new_id)
                words[idx] = word
                for pair in zip(word, word[1:]):
                    pair_counts[pair] += freqs[idx]
                    pair_to_words[pair].add(idx)
            pair_to_words.pop(best, None)
            pair_counts.pop(best, None)
            if verbose and (step + 1) % 200 == 0:
                print(f"  tokenizer: {step + 1}/{num_merges} merges")
        return cls(merges=merges)

    # --------------------------------------------------------------------- encoding
    def _encode_word(self, word: str):
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        ids = list(word.encode("utf-8"))
        while len(ids) > 1:
            pairs = set(zip(ids, ids[1:]))
            best = min(pairs, key=lambda p: self.merge_ranks.get(p, float("inf")))
            if best not in self.merge_ranks:
                break
            ids = _merge_word(ids, best, 256 + self.merge_ranks[best])
        self._cache[word] = ids
        return ids

    def encode(self, text: str, add_eos: bool = False):
        ids = []
        for part in self._special_split.split(text):
            if not part:
                continue
            if part in self.special_to_id:
                ids.append(self.special_to_id[part])
            else:
                for word in PRETOKENIZE.findall(part):
                    ids.extend(self._encode_word(word))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids, skip_special: bool = False) -> str:
        chunks = []
        for i in ids:
            i = int(i)
            if i in self.id_to_special:
                if not skip_special:
                    chunks.append(self.id_to_special[i].encode("utf-8"))
            elif i in self.vocab:
                chunks.append(self.vocab[i])
        return b"".join(chunks).decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ persistence
    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "byte-level-bpe",
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "merges": [list(m) for m in self.merges],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(merges=payload["merges"], special_tokens=payload["special_tokens"])
