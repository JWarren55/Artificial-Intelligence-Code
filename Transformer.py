import torch
from torch import nn

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
        
    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
         
        norm_x = (x - mean) / torch.sqrt(var + self.eps)

        return self.scale * norm_x + self.shift
    
class GELU(nn.Module):
    def __init__(self):
        super()=__init__()
    
    def forward(self, x):
        cubic_term = torch.pow(x, 3) * 0.044715
        inner = x + cubic_term
        factor = torch.sqrt(
            torch.tensor(2.0 / torch.pi))
        tanh_input = factor * inner
        output = .5 * x * (torch.tanh(tanh_input) + 1)
        return output

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super()=__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])
        )
        
    def forward(self, x):
        return self.layers(x)
    
class TransformerBlock(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        
## from Attention Mechanism
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length,
                 dropout, num_heads, qkv_bias=False):
        super().__init__()
        ## check heads
        assert (d_out % num_heads == 0),"d_out must be divisible by num_heads"
        ## Set Dimensions
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        ## Define Linear Layers
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        ## Output and Dropout
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        ## Create Mask
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length,
            context_length), diagonal=1)
        )
        
    ## Forward Functions
        def forward(self, x):
            b, num_tokens, d_in = x.shape
            
            # Compute Q, K, V
            keys = self.W_key(x)
            queries = self.W_query(x)
            values = self.W_value(x)
            
            # Split Heads
            keys = keys.view(b, num_tokens,
                             self.num_heads, self.head_dim)
            values = values.view(b, num_tokens,
                                 self.num_heads, self.head_dim)
            queries = queries.view(b, num_tokens,
                                   self.num_heads, self.head_dim)
            # Transpose
            keys = keys.transpose(1, 2)
            values = values.transpose(1, 2)
            queries = queries.transpose(1, 2)
            
            # Attention Scores
            attn_scores = queries @ keys.transpose(2, 3)
            
            # Apply Mask
            mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
            attn_scores.masked_fill_(mask_bool, -torch.inf)
            
            # Softmax
            attn_weights = torch.softmax(
                attn_scores / keys.shape[-1]**0.5, dim=-1)
            
            # Apply Dropout
            attn_weights = self.dropout(attn_weights)
            
            # Compute Context
            context_vec = (attn_weights @ values).transpose(1, 2)
            
            # Merge Heads
            context_vec = context_vec.contiguous().view(
                b, num_tokens, self.d_out)
            
            # Final
            context_vec = self.out_proj(context_vec)
            return context_vec
        
class TransformerBlock(nn.Module):
    def __init__(self, cfg,):
        super().__init__()
        ## 3 Multi-Head Attention
        self.att = MultiHeadAttention(cfg["emb_dim"], cfg["emb_dim"],
                                      cfg["context_length"], cfg["drop_rate"],
                                      cfg["n_heads"], cfg["qkv_bias"])
        ## 4 Feed Forward Layer
        self.ff = FeedForward(cfg)
        ## 5 Layer Normalication
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        ## 6 Dropout for Shortcut
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])
    
    ## 7 Define Forward Function
    def forward(self, x):
        ## 8 Save Shortcut to x
        shortcut = x
        ## 9 Apply First LayerNorm
        x = self.norm1(x)
        ## 10 Apply Attention
        x = self.att(x)
        ## 11 Apply Dropout
        x = self.drop_shortcut(x)
        ## 12 Add Residual Connection
        x = x + shortcut
        
        ## 13 Save Shortcut (FeedForward)
        shortcut = x
        ## 14 Apply Second LayerNorm
        x = self.norm2(x)
        ## 15 Apply FeedForward
        x = self.ff(x)
        ## 16 Apply Dropout
        x = self.drop_shortcut(x)
        ## 17 Add Residual Connection
        x = x + shortcut
        ## 18 Return Output
        return x