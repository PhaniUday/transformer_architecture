import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float):
        super().__init__()
        self.d_model = d_model # 512
        self.h = h # 8
        
        # We ensure that d_model is divisible by h
        assert d_model % h == 0, "d_model is not divisible by h"

        self.d_k = d_model // h # 64
        self.w_q = nn.Linear(d_model, d_model) # W^Q
        self.w_k = nn.Linear(d_model, d_model) # W^K
        self.w_v = nn.Linear(d_model, d_model) # W^V
        self.w_o = nn.Linear(d_model, d_model) # W^O
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        d_k = query.shape[-1]
        
        # (batch, h, seq_len, d_k) --> (batch, h, seq_len, seq_len)
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        
        # Masking: We replace values where mask == 0 with -1e9 (very small number)
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        # (batch, h, seq_len, seq_len) # Apply Softmax
        attention_weights = attention_scores.softmax(dim=-1)
        
        if dropout is not None:
            attention_weights = dropout(attention_weights)
        
        # (batch, h, seq_len, seq_len) @ (batch, h, seq_len, d_k) --> (batch, h, seq_len, d_k)
        return (attention_weights @ value), attention_weights

    def forward(self, q, k, v, mask):
        # q, k, v shape: (batch, seq_len, d_model)
        
        # 1. Linear Projection
        query = self.w_q(q) # (batch, seq_len, d_model)
        key = self.w_k(k)   # (batch, seq_len, d_model)
        value = self.w_v(v) # (batch, seq_len, d_model)

        # 2. Split into Heads
        # We reshape (batch, seq_len, d_model) --> (batch, seq_len, h, d_k)
        # Then transpose to (batch, h, seq_len, d_k) to make matrix multiply easier
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

        # 3. Calculate Attention
        x, self.attention_weights = MultiHeadAttention.attention(query, key, value, mask, self.dropout)
        
        # 4. Concatenate
        # (batch, h, seq_len, d_k) --> (batch, seq_len, h, d_k) --> (batch, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

        # 5. Output Projection
        return self.w_o(x)