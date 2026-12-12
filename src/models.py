"""Models.

MarbertClassifier  - the paper's model: a pre-trained BERT-base encoder (MARBERT or ARBERT)
                     + dropout + one linear layer.  With pooling="cls_pooler" it is exactly the
                     standard BERT sequence-classification head used for fine-tuning.
BiLSTMClassifier   - the simple course baseline (embedding -> 1 BiLSTM layer -> linear).
"""
import re

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

POOLINGS = ("cls_pooler", "cls_hidden", "mean")


class MarbertClassifier(nn.Module):
    """Encoder (12 layers, 768 hidden units, 12 heads) + classification head.

    pooling:
      cls_pooler : tanh(dense([CLS])) from BERT's pooler  -> the paper / standard BERT head
      cls_hidden : last-layer hidden state of [CLS]
      mean       : attention-masked mean of all last-layer token states (bonus variant)
    """

    def __init__(self, model_name, num_labels, pooling="cls_pooler", dropout=0.1, pretrained=True):
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}")
        if pretrained:
            self.encoder = AutoModel.from_pretrained(model_name)
        else:  # architecture only (used by the demo app, which then loads fine-tuned weights)
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_name))
        hidden = self.encoder.config.hidden_size
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)
        nn.init.normal_(self.classifier.weight, std=self.encoder.config.initializer_range)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        hidden_states = out.last_hidden_state                      # (batch, seq_len, 768)
        if self.pooling == "cls_pooler":
            features = out.pooler_output                           # (batch, 768)
        elif self.pooling == "cls_hidden":
            features = hidden_states[:, 0]
        else:  # mean over real tokens only (padding is masked out)
            mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
            features = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(self.dropout(features))             # (batch, num_labels) logits


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, num_labels, emb_dim=128, hidden_size=128, num_layers=1, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_size, num_labels)

    def forward(self, input_ids, lengths):
        x = self.embedding(input_ids)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)                    # h_n: (num_layers * 2, batch, hidden)
        features = torch.cat([h_n[-2], h_n[-1]], dim=1)    # last forward + last backward state of the top layer
        return self.classifier(self.dropout(features))


def make_param_groups(model, lr, weight_decay=0.0, llrd=1.0):
    """Optimizer parameter groups for MarbertClassifier.

    * weight decay is not applied to biases and LayerNorm weights,
    * llrd (layer-wise learning-rate decay): the classifier and pooler use `lr`; every encoder layer
      below uses lr * llrd**(distance from the top). llrd = 1.0 means one learning rate everywhere
      (the paper's setting).
    """
    num_layers = model.encoder.config.num_hidden_layers
    groups = {}
    for name, param in model.named_parameters():
        match = re.search(r"encoder\.layer\.(\d+)\.", name)
        if match:
            depth = num_layers - int(match.group(1))      # top layer -> 1, bottom layer -> 12
        elif "embeddings" in name:
            depth = num_layers + 1                        # embeddings are the deepest
        else:
            depth = 0                                     # pooler + classifier
        wd = 0.0 if (name.endswith(".bias") or "LayerNorm" in name) else weight_decay
        groups.setdefault((lr * (llrd ** depth), wd), []).append(param)
    return [{"params": params, "lr": layer_lr, "weight_decay": wd} for (layer_lr, wd), params in groups.items()]
