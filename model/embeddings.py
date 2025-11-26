import torch
import torch.nn as nn
import math

class InputEmbeddings(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        # The embedding layer is a lookup table
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        # x shape: (batch_size, seq_len)
        # We multiply by sqrt(d_model) as described in section 3.4 of the paper
        # This acts as a scaling factor to stabilize gradients
        return self.embedding(x) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, seq_len: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        # Create a matrix of shape (seq_len, d_model)
        pe = torch.zeros(seq_len, d_model)
        
        # Create a vector of shape (seq_len, 1)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        
        # Create the division term for the denominator: 10000^(2i/d_model)
        # We use exp(log(...)) for numerical stability
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # Apply Sin to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        
        # Apply Cos to odd indices
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add a batch dimension: (1, seq_len, d_model) so it broadcasts automatically
        pe = pe.unsqueeze(0)

        # Register as a buffer. This means it is part of the state_dict (saved with model)
        # but it is NOT a trainable parameter (gradients won't update it).
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        
        # Add the positional encoding to the input embeddings
        # We slice pe to the current sequence length (x.shape[1]) just in case the input is shorter than max seq_len
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False)
        
        return self.dropout(x)