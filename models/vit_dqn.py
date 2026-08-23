"""ViT-style transformer Q-network for masked, variable-size action sets.

Tokens = per-action features (token 0 = CLOSE, tokens 1.. = candidate legs);
airport ids are embedded, everything else passes through a linear projection;
a [CTX] token carries global episode features. A transformer encoder mixes the
set; a dueling head produces Q(s, a) per action token (pointer-style: actions
are scored, not indexed), with masked actions at -inf.

Double DQN + dueling + prioritized replay + target network live in train.py /
models/replay_buffer.py; this module is the function approximator only.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

# feature indices that hold airport ids (see env TOKEN_FEATURES)
DEP_AIRPORT_COL = 5
ARR_AIRPORT_COL = 6
NEG_INF = -1e9


class ViTDQN(nn.Module):
    def __init__(self, n_token_features: int, n_global_features: int,
                 max_airports: int = 64, d_model: int = 128, n_heads: int = 4,
                 depth: int = 3, d_ff: int = 256, airport_dim: int = 16,
                 dropout: float = 0.0):
        super().__init__()
        self.airport_emb = nn.Embedding(max_airports, airport_dim)
        n_numeric = n_token_features - 2  # minus the two airport-id columns
        self.token_proj = nn.Sequential(
            nn.Linear(n_numeric + 2 * airport_dim, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        self.ctx_proj = nn.Sequential(
            nn.Linear(n_global_features, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth,
                                             enable_nested_tensor=False)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.adv_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor,
                global_feats: torch.Tensor) -> torch.Tensor:
        """tokens [B,K,F] float; mask [B,K] bool (True = valid action);
        global [B,G] float  ->  Q [B,K] with masked entries at -inf."""
        B, K, F = tokens.shape
        dep = tokens[..., DEP_AIRPORT_COL].long().clamp_(0, self.airport_emb.num_embeddings - 1)
        arr = tokens[..., ARR_AIRPORT_COL].long().clamp_(0, self.airport_emb.num_embeddings - 1)
        numeric_cols = [i for i in range(F) if i not in (DEP_AIRPORT_COL, ARR_AIRPORT_COL)]
        numeric = tokens[..., numeric_cols]
        x = self.token_proj(torch.cat(
            [numeric, self.airport_emb(dep), self.airport_emb(arr)], dim=-1))
        ctx = self.ctx_proj(global_feats).unsqueeze(1)          # [B,1,D]
        seq = torch.cat([ctx, x], dim=1)                        # [B,1+K,D]

        # attention padding: CTX always attended; fully-masked rows (terminal
        # states in a replay batch) keep CTX to avoid NaNs
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mask.device),
                         ~mask], dim=1)
        h = self.encoder(seq, src_key_padding_mask=pad)
        v = self.value_head(h[:, 0])                            # [B,1]
        adv = self.adv_head(h[:, 1:]).squeeze(-1)               # [B,K]

        maskf = mask.float()
        n_valid = maskf.sum(dim=1, keepdim=True).clamp(min=1)
        adv_mean = (adv * maskf).sum(dim=1, keepdim=True) / n_valid
        q = v + adv - adv_mean
        return q.masked_fill(~mask, NEG_INF)


def masked_epsilon_greedy(q: torch.Tensor, mask: torch.Tensor, eps: float,
                          generator: torch.Generator | None = None) -> torch.Tensor:
    """Per-row epsilon-greedy over valid actions. q,mask [B,K] -> [B] long."""
    B, K = q.shape
    greedy = q.argmax(dim=1)
    # sample uniformly among valid actions
    probs = mask.float()
    probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1)
    rand_action = torch.multinomial(probs, 1, generator=generator).squeeze(1)
    coin = torch.rand(B, generator=generator, device=q.device) < eps
    return torch.where(coin, rand_action, greedy)
