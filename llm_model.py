import math
import torch
from torch import nn
from dataclasses import dataclass

@dataclass
class ModelConfig:
    # GQA
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_kv_heads: int = 4
    head_dim: int = 32
    hidden_dim: int = 512
    intermediate_dim: int = 512
    vocab_size: int = 0

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)

def apply_rotary_pos_emb(x: torch.Tensor, seq_len: int, head_dim: int) -> torch.Tensor:
    """
    x: (batch, heads, seq_len, head_dim)
    return: 应用 RoPE 后的 x
    """
    # 计算频率
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=x.device).float() / head_dim))

    # 位置 m
    t = torch.arange(seq_len, device=x.device).float()
    
    # m * θ_i
    freqs = torch.einsum('i,j->ij', t, inv_freq)  # (seq_len, head_dim//2)
    freqs = freqs.to(x.device)

    # cos 和 sin
    emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, head_dim)
    cos_emb = emb.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim)
    sin_emb = emb.sin().unsqueeze(0).unsqueeze(0)
    
    # 应用旋转
    x_rotated = (x * cos_emb) + (rotate_half(x) * sin_emb)
    return x_rotated

class GQAttention(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.attention_heads = config.num_attention_heads
        self.kv_heads = config.num_kv_heads
        # 每个 KV 对应几个 Head
        self.groups = config.num_attention_heads // config.num_kv_heads

        self.head_dim = config.head_dim
        self.hidden_dim = config.hidden_dim
    
        self.k_proj = nn.Linear(
            config.hidden_dim,
            config.head_dim * config.num_kv_heads,
            bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_dim,
            config.head_dim * config.num_kv_heads,
            bias=False
        )
        self.q_proj = nn.Linear(
            config.hidden_dim,
            config.head_dim * config.num_attention_heads,
            bias=False
        )
    
    def forward(self, x: torch.tensor) -> torch.tensor:
        # x: (batch, seq_len, hidden_states)
        batch, seq_len, hidden_dim = x.shape
        
        # Q: (batch, attention_heads, seq_len, head_dim)
        Q = self.q_proj(x)
        Q = Q.reshape(batch, seq_len, self.attention_heads, self.head_dim)
        Q = Q.transpose(1, 2)
        Q = apply_rotary_pos_emb(Q, seq_len, self.head_dim)

        # K: (batch, attention_heads, seq_len, head_dim)
        K = self.k_proj(x)
        K = K.reshape(batch, seq_len, self.kv_heads, self.head_dim)
        # 对齐 Heads
        # 注: repeat_interleave 使用的是 copy
        K = K.repeat_interleave(self.groups, dim=2)
        K = K.transpose(1, 2)
        K = apply_rotary_pos_emb(K, seq_len, self.head_dim)

        # V: (batch, attention_heads, seq_len, head_dim)
        V = self.v_proj(x)
        V = V.reshape(batch, seq_len, self.kv_heads, self.head_dim)
        V = V.repeat_interleave(self.groups, dim=2)
        V = V.transpose(1, 2)

        # scores: (batch, attention_heads, seq_len, seq_len)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # causal mask
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1)

        # apply causal mask
        scores = scores.masked_fill(causal_mask == 1, float('-inf'))

        # calculate attention
        attn_weights = nn.functional.softmax(scores, dim=-1)

        # output: (batch, attention_heads, seq_len, head_dim)
        output = attn_weights @ V
        # 拼接多头结果
        # -> (batch, seq_len, hidden_dim)
        # hidden_dim = attention_heads * head_dim
        output = output.transpose(1, 2)
        output = output.reshape(batch, seq_len, -1)
        
        return output

class FeedForward(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.fc1 = nn.Linear(
            config.num_attention_heads * config.head_dim,
            config.intermediate_dim,
            bias=True
        )
        self.activate_fn = nn.ReLU()
        self.fc2 = nn.Linear(
            config.intermediate_dim,
            config.hidden_dim,
            bias=True
        )

    def forward(self, x: torch.tensor) -> torch.tensor:
        output = self.fc1(x)
        output = self.activate_fn(output)
        output = self.fc2(output)
        output = self.activate_fn(output)
        return output
    
class ModelBlock(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self.attention = GQAttention(config)
        self.ffn = FeedForward(config)
    
    def forward(self, x: torch.tensor) -> torch.tensor:
        output = self.attention(x)
        output = self.ffn(output)
        return output

class GQALanguageModel(nn.Module):
    
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.blocks = nn.ModuleList([ModelBlock(config) for _ in range(config.num_hidden_layers)])
        self.embed  = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.logits_proj = nn.Linear(config.hidden_dim, config.vocab_size)
    
    def forward(self, input_ids) -> torch.tensor:
        # x: (batch, seq_len, ids)
        output = self.embed(input_ids)

        for block in self.blocks:
            output = block(output)

        output = self.logits_proj(output)

        return output




