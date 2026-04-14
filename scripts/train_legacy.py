import math

from train_core import main as shared_main
import train_core as shared

import torch
import torch.nn as nn
import torch.nn.functional as F


class LegacyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return self.weight * x


class LegacySelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(hidden_size) // int(num_heads)
        if self.num_heads * self.head_dim != int(hidden_size):
            raise ValueError("hidden_size must be divisible by num_heads")

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        bsz, seq_len, hidden = x.shape
        q = (
            self.q_proj(x)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        probs = F.softmax(scores.float(), dim=-1).type_as(scores)
        probs = self.attn_dropout(probs)
        out = probs @ v
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden)
        return self.resid_dropout(self.o_proj(out))


class LegacyFeedForward(nn.Module):
    def __init__(self, hidden_size: int, dropout: float):
        super().__init__()
        inter = int(hidden_size * 8 / 3)
        inter = max(64, 64 * ((inter + 63) // 64))
        self.gate_proj = nn.Linear(hidden_size, inter, bias=False)
        self.up_proj = nn.Linear(hidden_size, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class LegacyBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.input_layernorm = LegacyRMSNorm(hidden_size)
        self.self_attn = LegacySelfAttention(hidden_size, num_heads, dropout)
        self.post_attention_layernorm = LegacyRMSNorm(hidden_size)
        self.mlp = LegacyFeedForward(hidden_size, dropout)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class LegacyBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        max_position_embeddings: int,
        dropout: float,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.pos_embed = nn.Embedding(max_position_embeddings, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [LegacyBlock(hidden_size, num_heads, dropout) for _ in range(num_layers)]
        )
        self.norm = LegacyRMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids=None, use_cache=False, **kwargs):
        del use_cache, kwargs
        if input_ids is None:
            raise ValueError("input_ids is required")
        bsz, seq_len = input_ids.shape
        pos = (
            torch.arange(seq_len, device=input_ids.device)
            .unsqueeze(0)
            .expand(bsz, seq_len)
        )
        x = self.embed_tokens(input_ids) + self.pos_embed(pos)
        x = self.dropout(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits


class LegacyTinyCharLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        max_position_embeddings: int,
        dropout: float,
    ):
        super().__init__()
        self.backbone = LegacyBackbone(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            max_position_embeddings=max_position_embeddings,
            dropout=dropout,
        )

    def forward(self, x, h0=None):
        del h0
        logits = self.backbone(input_ids=x, use_cache=False)
        return logits, None


def build_model_legacy_strict(
    vocab_size: int,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    max_position_embeddings: int,
):
    del num_kv_heads
    return LegacyTinyCharLM(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        max_position_embeddings=max_position_embeddings,
        dropout=0.1,
    )


if __name__ == "__main__":
    # Use a dedicated strict trainer for legacy checkpoints/layouts.
    # No key remap compatibility is performed in this path.
    shared.build_model = build_model_legacy_strict
    shared_main()
