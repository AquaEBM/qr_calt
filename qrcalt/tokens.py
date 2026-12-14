"""Vocabulary, tokenizer, pre-tokenized datasets and the mask classifier (needs torch / transformers / calt)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput

from .tokenization import TokenIds


def build_tokenizer(charset: str, group: int):
    from calt.io.tokenizer import get_tokenizer
    from calt.io.vocabulary.config import VocabConfig
    return get_tokenizer(VocabConfig(list(charset) + [f"B{i}" for i in range(2 ** group)], {}))


def token_ids(tok, charset: str, group: int) -> TokenIds:
    cv = tok.convert_tokens_to_ids
    return TokenIds(np.array([cv(f"B{v}") for v in range(2 ** group)]), {c: cv(c) for c in charset},
                    tok.bos_token_id, tok.eos_token_id, tok.pad_token_id, len(tok))


def detok(text: str) -> str:
    return "".join(text.split())


class TokDataset(Dataset):
    """Items for CALT's pre-tokenized collator path ({'input': ids, 'target': ids}) or, for classification, ({'input_ids', 'labels'})."""

    def __init__(self, tdir: Path, task: str, masks: np.ndarray):
        tdir = Path(tdir)
        self.task, self.masks = task, masks
        self.inp = np.load(tdir / "inputs.npy", mmap_mode="r")
        if task == "decode":
            self.tgt, self.tlen = np.load(tdir / "targets.npy", mmap_mode="r"), np.load(tdir / "tlens.npy")

    def __len__(self): return len(self.inp)

    def __getitem__(self, i):
        if self.task == "decode":
            return {"input": self.inp[i].tolist(), "target": self.tgt[i, :self.tlen[i]].tolist()}
        return {"input_ids": self.inp[i].astype(np.int64), "labels": int(self.masks[i])}


def classify_collator(batch):
    ids = torch.tensor(np.stack([b["input_ids"] for b in batch]))
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": torch.tensor([b["labels"] for b in batch])}


class MaskClassifierConfig(PretrainedConfig):
    model_type = "qr_mask_classifier"

    def __init__(self, vocab_size=64, d_model=512, num_layers=6, heads=8, ffn=2048, dropout=0.1, max_len=256, pad_token_id=0, **kw):
        super().__init__(pad_token_id=pad_token_id, **kw)
        self.vocab_size, self.d_model, self.num_layers, self.heads, self.ffn, self.dropout, self.max_len = vocab_size, d_model, num_layers, heads, ffn, dropout, max_len
        self.num_labels = 8                                    # exactly the 8 mask patterns


class MaskClassifier(PreTrainedModel):
    """Encoder-only Transformer, mean pooling, a linear head with exactly 8 outputs."""
    config_class = MaskClassifierConfig

    def __init__(self, config):
        super().__init__(config)
        self.emb, self.pos = nn.Embedding(config.vocab_size, config.d_model), nn.Embedding(config.max_len, config.d_model)
        layer = nn.TransformerEncoderLayer(config.d_model, config.heads, config.ffn, config.dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.num_layers, norm=nn.LayerNorm(config.d_model), enable_nested_tensor=False)
        self.head = nn.Linear(config.d_model, 8)
        self.post_init()

    def forward(self, input_ids, attention_mask=None, labels=None, **kw):
        x = self.emb(input_ids) + self.pos(torch.arange(input_ids.shape[1], device=input_ids.device))
        pad = None if attention_mask is None else attention_mask == 0
        h = self.encoder(x, src_key_padding_mask=pad)
        m = torch.ones_like(input_ids, dtype=h.dtype) if attention_mask is None else attention_mask.to(h.dtype)
        logits = self.head((h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True))
        loss = nn.functional.cross_entropy(logits.float(), labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)
