import torch
from torch import nn
from transformers import AutoConfig, AutoModel


class LSTMClassifier(nn.Module):
    """Simple baseline: Embedding -> 1-layer LSTM -> Dropout -> Linear."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 3,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.drop(self.embedding(input_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)
        last_hidden = self.drop(h_n[-1])
        return self.fc(last_hidden)


def _load_config_and_model(model_name: str, output_hidden_states: bool = False):
    """Load HF config and encoder, falling back to local cache when offline."""
    try:
        config = AutoConfig.from_pretrained(model_name)
        if output_hidden_states:
            config.output_hidden_states = True
        encoder = AutoModel.from_pretrained(model_name, config=config, use_kernels=False)
    except Exception:
        config = AutoConfig.from_pretrained(model_name, local_files_only=True)
        if output_hidden_states:
            config.output_hidden_states = True
        encoder = AutoModel.from_pretrained(
            model_name, config=config, local_files_only=True, use_kernels=False
        )
    encoder.use_kernels = False
    return config, encoder


class MARBERTClassifier(nn.Module):
    """Faithful BERT-Base sequence classifier matching the paper's setup.

    Architecture:
      UBC-NLP/MARBERT (12 layers, 768 hidden, 12 heads, 100K WordPiece)
      -> [CLS] pooler_output (768) -> Dropout(0.1) -> Linear(768, 3)
    """

    def __init__(
        self,
        model_name: str = "UBC-NLP/MARBERT",
        num_classes: int = 3,
        dropout: float | None = None,
    ) -> None:
        super().__init__()
        self.config, self.encoder = _load_config_and_model(model_name, output_hidden_states=False)
        drop_prob = self.config.hidden_dropout_prob if dropout is None else dropout
        self.dropout = nn.Dropout(drop_prob)
        self.classifier = nn.Linear(self.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(outputs.pooler_output)
        return self.classifier(pooled)


class ImprovedMARBERTClassifier(nn.Module):
    """Bonus improved MARBERT architecture for dialectal Arabic sentiment analysis.

    Variants (selected strictly on the validation set):
      - "layer_pool_msd": Learned softmax-weighted aggregation of the last 4
        Transformer layers, followed by [CLS] + masked Mean + masked Max pooling
        (2304-d) -> LayerNorm -> 5-branch Multi-Sample Dropout -> Linear(2304, 3).
      - "bilstm_msd": MARBERT last hidden states -> 1-layer BiLSTM (256 hidden/dir)
        -> masked Mean + masked Max pooling (1024-d) -> LayerNorm ->
        5-branch Multi-Sample Dropout -> Linear(1024, 3).
    """

    def __init__(
        self,
        model_name: str = "UBC-NLP/MARBERT",
        num_classes: int = 3,
        variant: str = "layer_pool_msd",
        num_layers_agg: int = 4,
        msd_branches: int = 5,
        msd_dropout: float = 0.3,
        bilstm_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.num_layers_agg = num_layers_agg
        self.config, self.encoder = _load_config_and_model(model_name, output_hidden_states=True)
        hidden_size = self.config.hidden_size

        if variant == "layer_pool_msd":
            self.layer_weights = nn.Parameter(torch.zeros(num_layers_agg))
            feat_dim = hidden_size * 3
        elif variant == "bilstm_msd":
            self.bilstm = nn.LSTM(
                input_size=hidden_size,
                hidden_size=bilstm_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            feat_dim = bilstm_hidden * 4
        else:
            raise ValueError(f"Unknown improved variant: {variant}")

        self.norm = nn.LayerNorm(feat_dim)
        self.dropouts = nn.ModuleList([nn.Dropout(msd_dropout) for _ in range(msd_branches)])
        self.classifier = nn.Linear(feat_dim, num_classes)

    @staticmethod
    def _masked_mean_max(
        seq_output: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = attention_mask.unsqueeze(-1).float()
        summed = (seq_output * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        mean_pool = summed / counts

        masked_for_max = seq_output.masked_fill(mask == 0, -1e4)
        max_pool = masked_for_max.max(dim=1).values
        return mean_pool, max_pool

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        if self.variant == "layer_pool_msd":
            top_layers = torch.stack(outputs.hidden_states[-self.num_layers_agg :], dim=0)
            weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
            agg_seq = (top_layers * weights).sum(dim=0)
            cls_vec = agg_seq[:, 0, :]
            mean_pool, max_pool = self._masked_mean_max(agg_seq, attention_mask)
            features = torch.cat([cls_vec, mean_pool, max_pool], dim=-1)
        else:
            seq_out = outputs.last_hidden_state
            lstm_out, _ = self.bilstm(seq_out)
            mean_pool, max_pool = self._masked_mean_max(lstm_out, attention_mask)
            features = torch.cat([mean_pool, max_pool], dim=-1)

        features = self.norm(features)
        logits = sum(self.classifier(drop(features)) for drop in self.dropouts) / len(self.dropouts)
        return logits
