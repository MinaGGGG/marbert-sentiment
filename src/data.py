"""Data loading: processed CSV splits -> datasets, collators (batching) and loaders."""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .utils import load_json

PAD, UNK = "<pad>", "<unk>"
_PUNCT = re.compile(r"([^\w\s])")  # every punctuation mark / emoji becomes its own token


def load_labels(data_dir) -> list:
    """Class names in a fixed order (alphabetical, written by prepare_data.py)."""
    return load_json(Path(data_dir) / "labels.json")["labels"]


def load_split(data_dir, split, labels, max_samples=None, seed=42):
    """Read data_dir/<split>.csv -> (list of texts, list of integer label ids)."""
    df = pd.read_csv(Path(data_dir) / f"{split}.csv", encoding="utf-8")
    label2id = {name: i for i, name in enumerate(labels)}
    texts = df["text"].astype(str).tolist()
    ids = df["label"].map(label2id).astype(int).tolist()
    if max_samples and len(texts) > max_samples:  # quick experiments / very large datasets
        texts, _, ids, _ = train_test_split(texts, ids, train_size=max_samples, stratify=ids, random_state=seed)
    return texts, ids


class TextDataset(Dataset):
    def __init__(self, texts, label_ids):
        self.texts, self.label_ids = texts, label_ids

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.label_ids[i]


class TransformerCollator:
    """Tokenise a batch with the model's own WordPiece tokenizer.

    Padding is dynamic (up to the longest text in the batch, never beyond max_length),
    which gives the same result as padding everything to 256 but is much faster.
    """

    def __init__(self, tokenizer, max_length):
        self.tokenizer, self.max_length = tokenizer, max_length

    def __call__(self, batch):
        texts, label_ids = zip(*batch)
        enc = self.tokenizer(list(texts), truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
        out = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        if "token_type_ids" in enc:
            out["token_type_ids"] = enc["token_type_ids"]
        out["labels"] = torch.tensor(label_ids, dtype=torch.long)
        return out


def simple_tokenize(text: str) -> list:
    """Baseline tokenizer: split off punctuation, then split on spaces."""
    return _PUNCT.sub(r" \1 ", text).split()


class Vocab:
    """Word-level vocabulary for the BiLSTM baseline (built from the TRAIN split only)."""

    def __init__(self, itos):
        self.itos = itos
        self.stoi = {tok: i for i, tok in enumerate(itos)}

    @classmethod
    def build(cls, texts, min_freq=2, max_size=50000):
        counts = Counter(tok for t in texts for tok in simple_tokenize(t))
        words = [w for w, c in counts.most_common(max_size - 2) if c >= min_freq]
        return cls([PAD, UNK] + words)

    def __len__(self):
        return len(self.itos)

    def encode(self, text, max_len):
        ids = [self.stoi.get(tok, 1) for tok in simple_tokenize(text)][:max_len]
        return ids or [1]  # never return an empty sequence


class BiLSTMCollator:
    def __init__(self, vocab, max_len):
        self.vocab, self.max_len = vocab, max_len

    def __call__(self, batch):
        texts, label_ids = zip(*batch)
        seqs = [self.vocab.encode(t, self.max_len) for t in texts]
        lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        ids = torch.zeros(len(seqs), int(lengths.max()), dtype=torch.long)  # 0 = <pad>
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return {"input_ids": ids, "lengths": lengths, "labels": torch.tensor(label_ids, dtype=torch.long)}


def make_loader(dataset, collate_fn, batch_size, shuffle, seed, num_workers=0):
    generator = torch.Generator()
    generator.manual_seed(seed)  # same seed -> same shuffling order
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        generator=generator if shuffle else None,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def class_weights(label_ids, num_labels) -> np.ndarray:
    """'Balanced' weights: n_samples / (n_classes * n_samples_of_class)."""
    counts = np.bincount(label_ids, minlength=num_labels)
    return len(label_ids) / (num_labels * np.maximum(counts, 1))
