import torch
import torch.nn as nn
from model.attention import MultiHeadAttention
from model.layers import FeedForwardBlock, LayerNormalization

class ResidualConnection(nn.Module):
    """
    A helper class to implement: Output = LayerNorm(x + Sublayer(x))
    """
    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()

    def forward(self, x, sublayer):
        # We apply the sublayer (e.g., Attention or FFN),
        # then dropout, then add original x (Residual), then Normalize.
        return self.norm(x + self.dropout(sublayer(x)))

class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float):
        super().__init__()
        # Sub-layer 1: Self-Attention
        self.self_attention_block = MultiHeadAttention(d_model, h, dropout)
        self.residual_connections_1 = ResidualConnection(dropout)
        
        # Sub-layer 2: Feed Forward
        self.feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        self.residual_connections_2 = ResidualConnection(dropout)

    def forward(self, x, src_mask):
        # 1. Self Attention -> Add & Norm
        # Note: We use a lambda function to pass the specific arguments to the attention layer
        x = self.residual_connections_1(x, lambda x: self.self_attention_block(x, x, x, src_mask))
        
        # 2. Feed Forward -> Add & Norm
        x = self.residual_connections_2(x, self.feed_forward_block)
        return x

class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float):
        super().__init__()
        # Sub-layer 1: Masked Self-Attention
        self.self_attention_block = MultiHeadAttention(d_model, h, dropout)
        self.residual_connections_1 = ResidualConnection(dropout)
        
        # Sub-layer 2: Cross-Attention (Encoder-Decoder Attention)
        self.cross_attention_block = MultiHeadAttention(d_model, h, dropout)
        self.residual_connections_2 = ResidualConnection(dropout)
        
        # Sub-layer 3: Feed Forward
        self.feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        self.residual_connections_3 = ResidualConnection(dropout)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        # 1. Masked Self-Attention (Query=x, Key=x, Value=x)
        # We use tgt_mask here to hide future words
        x = self.residual_connections_1(x, lambda x: self.self_attention_block(x, x, x, tgt_mask))
        
        # 2. Cross-Attention (Query=x, Key=encoder_output, Value=encoder_output)
        # We use src_mask here so the decoder doesn't attend to padding tokens in the source
        x = self.residual_connections_2(x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
        
        # 3. Feed Forward
        x = self.residual_connections_3(x, self.feed_forward_block)
        return x