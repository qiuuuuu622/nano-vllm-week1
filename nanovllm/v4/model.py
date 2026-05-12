from src.deepseek_block import * 
from src.transformer_modules.embedding_module import * 
import torch.nn as nn

class DeepSeekV4LM(nn.Module):
    def __init__(self, config: DeepSeekV4LMConfig):
        self.config = config
        self.vocab_size = config.vocab_size
        self.d_model = config.d_model
        self.n_layers = config.n_layers
        self.max_seq_len = config.max_seq_len
        self.pad_token_id = config.pad_token_id
        self.ignore_index = config.ignore_index
        self.labels_are_shifted = config.labels_are_shifted
        self.ignore_pad_token_in_loss = config.ignore_pad_token_in_loss
        self.use_mhc = config.use_mhc
        self.use_mtp = config.use_mtp
    
        self.embedding = TokenEmbedding(
            EmbeddingConfig(
                vocab_size=config.vocab_size,
                d_model=config.d_model,
                pad_token_id=config.pad_token_id,
                max_seq_len=config.max_seq_len,
                embedding_dropout=config.embedding_dropout,
                scale_embeddings=config.scale_embeddings,
                init_std=config.init_std,
                tie_word_embeddings=config.tie_word_embeddings,
            )
        )
        
        self.blocks = nn.ModuleList(
            [
                DeepSeekV4Block(config=config, layer_idx=i)
                for i in range(config.n_layers)
            ]
        )
        
        if config.use_mhc and config.mhc_collapse_mode == "readout":
            self.mhc_readout = HyperConnectionReadout(
                n_hc=config.n_hc,
                init="mean",
            )
        else:
            self.mhc_readout = None









