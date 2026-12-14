import sys
sys.path.insert(0, ".")
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
import numpy as np
from qrcalt import tokens


def test_classifier_has_exactly_eight_outputs():
    cfg = tokens.MaskClassifierConfig(vocab_size=50, d_model=32, num_layers=2, heads=4, ffn=64, max_len=40, pad_token_id=0)
    m = tokens.MaskClassifier(cfg)
    out = m(input_ids=torch.randint(0, 50, (3, 30)), attention_mask=torch.ones(3, 30, dtype=torch.long), labels=torch.tensor([0, 7, 3]))
    assert out.logits.shape == (3, 8) and out.loss.item() > 0
