import torch
import torch.nn as nn
from torch.utils.data import Dataset
from pathlib import Path

# HuggingFace libraries
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

def get_all_sentences(ds, lang):
    """
    Generator function that yields one sentence at a time from the dataset.
    (This allows us to stream data without loading terabytes into RAM).
    """
    for item in ds:
        yield item['translation'][lang]

def get_or_build_tokenizer(config, ds, lang):
    """
    Builds a tokenizer if it doesn't exist, or loads it if it does.
    
    Args:
        config: A dictionary containing file paths.
        ds: The dataset.
        lang: The language (e.g., "en", "it").
    """
    # Path where we will save the tokenizer file
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    
    if not Path.exists(tokenizer_path):
        # Initialize a WordLevel tokenizer (splits text by spaces and maps words to IDs)
        # We use WordLevel for simplicity here, but BPE is standard for production.
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace() # (Split sentences by whitespace)
        
        # The Trainer defines how the tokenizer learns the vocabulary
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
        
        # Train the tokenizer on the dataset sentences
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
        
        # Save to disk so we don't have to re-train every time
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    return tokenizer

class BilingualDataset(Dataset):
    def __init__(self, ds, tokenizer_src, tokenizer_tgt, src_lang, tgt_lang, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

        # Pre-calculate the IDs for special tokens
        self.sos_token = torch.tensor([tokenizer_tgt.token_to_id("[SOS]")], dtype=torch.int64)
        self.eos_token = torch.tensor([tokenizer_tgt.token_to_id("[EOS]")], dtype=torch.int64)
        self.pad_token = torch.tensor([tokenizer_tgt.token_to_id("[PAD]")], dtype=torch.int64)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        # Get the source and target text pair
        src_target_pair = self.ds[idx]
        src_text = src_target_pair['translation'][self.src_lang]
        tgt_text = src_target_pair['translation'][self.tgt_lang]

        # Convert text to integers (token IDs)
        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        # Calculate padding needed
        # (We need fixed length sequences, so we subtract current length from max seq_len)
        enc_num_padding_tokens = self.seq_len - len(enc_input_tokens) - 2 # -2 for SOS and EOS
        dec_num_padding_tokens = self.seq_len - len(dec_input_tokens) - 1 # -1 for SOS only

        # If sentence is too long, we truncate it (cut it off)
        if enc_num_padding_tokens < 0 or dec_num_padding_tokens < 0:
            raise ValueError("Sentence is too long")

        # Create the Encoder Input: [SOS] + tokens + [EOS] + [PAD]...
        encoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(enc_input_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * enc_num_padding_tokens, dtype=torch.int64),
            ],
            dim=0,
        )

        # Create the Decoder Input: [SOS] + tokens + [PAD]...
        # (Does NOT have EOS, because decoder is generating the sequence)
        decoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(dec_input_tokens, dtype=torch.int64),
                torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64),
            ],
            dim=0,
        )

        # Create the Label (Expected Output): tokens + [EOS] + [PAD]...
        # (This is what we compare the model output against)
        label = torch.cat(
            [
                torch.tensor(dec_input_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * dec_num_padding_tokens, dtype=torch.int64),
            ],
            dim=0,
        )

        # VERIFICATION: Ensure all tensors are the correct size (seq_len)
        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        # Create Masks
        # 1. Encoder Mask: (1, 1, seq_len)
        # We only want to mask the PAD tokens. (input != pad_token).
        # This creates a boolean vector: True for real words, False for PAD.
        # We unsqueeze to add dimensions for batch and heads.
        encoder_mask = (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int() 

        # 2. Decoder Mask: (1, seq_len, seq_len)
        # We need to mask PAD tokens AND future tokens.
        # casual_mask function (defined below) creates the triangular matrix.
        decoder_mask = (decoder_input != self.pad_token).unsqueeze(0).int() & causal_mask(decoder_input.size(0))

        return {
            "encoder_input": encoder_input, # (seq_len)
            "decoder_input": decoder_input, # (seq_len)
            "encoder_mask": encoder_mask,   # (1, 1, seq_len)
            "decoder_mask": decoder_mask,   # (1, seq_len, seq_len)
            "label": label,                 # (seq_len)
            "src_text": src_text,
            "tgt_text": tgt_text,
        }

def causal_mask(size):
    """
    Creates a square matrix where the upper triangle is masked (0) 
    and the lower triangle is visible (1).
    Example for size=3:
    [[1, 0, 0],
     [1, 1, 0],
     [1, 1, 1]]
    """
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0 # Returns boolean mask (True where value is 0 in upper triangle)