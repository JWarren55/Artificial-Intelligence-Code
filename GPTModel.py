## Downloading Dataset using urllib
import urllib.request
import torch
import tiktoken
from torch import nn
from torch.utils.data import Dataset, DataLoader

url = ("https://raw.githubusercontent.com/shamirtowsif/machinelearningclass/refs/heads/main/the-verdict.txt")

file_path = "Dataset/the-verdict.txt"

urllib.request.urlretrieve(url, file_path)

## Reading and Inspecting the Dataset
with open("Dataset/the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

print("Total number of character:", len(raw_text))
print(raw_text[:99])

## Copy GPTDataset V1 from WorkingWithTextData
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        
        token_ids = tokenizer.encode(txt)

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]

            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]
    
## Copy create_dataloader_v1 from WorkingWithTextData
def create_dataloader_v1(txt, batch_size=4, max_length=256, 
                            stride=128, shuffle=True,
                            drop_last=True, num_workers=0):

    tokenizer = tiktoken.get_encoding("gpt2")

    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
        )
    
    return dataloader

## Copy MultiHeadAttention class from MultiHeadAttention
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
    
## Copy LayerNorm class from Transformer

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
    
## Copy GELU class from Transformer

class GELU(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        cubic_term = torch.pow(x, 3) * 0.044715
        inner = x + cubic_term
        factor = torch.sqrt(
            torch.tensor(2.0 / torch.pi))
        tanh_input = factor * inner
        output = .5 * x * (torch.tanh(tanh_input) + 1)
        return output
    
## Copy FeedForward class from Transformer
    
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])
        )
        
    def forward(self, x):
        return self.layers(x)
    
## Copy TransformerBlock class from Transformer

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
    
## GPT_CONFIG_124M
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768, # embeding dimensions
    "n_heads": 12, # number of attentions heads
    "n_layers": 12, # 12 layers
    "drop_rate": 0.1, # drop 10%
    "qkv_bias": False # Query-Key-VAlue bias
}

## New Code - Initialize GPT Model

class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        ## 50257 x 768
        
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        ## 1024 x 768
        
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        
        ## Init Transformer Blocks
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for i in range(cfg["n_layers"])]
        )
        
        ## Init Output Layers
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )
        
    ## Forward Pass - Input Shape
    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        ## Token Embedding
        tok_embeds = self.tok_emb(in_idx) ## 2 x 1024
        ## Positional Embeddings
        pos_embeds = self.pos_emb(torch.arange(
            seq_len, device=in_idx.device))
        ##Combine Embeddings
        x = tok_embeds + pos_embeds ## size 2 x content_length x emb_dim
        x = self.drop_emb(x)
        ## Transformer Processing
        x = self.trf_blocks(x)
        ## Final Normalization
        x = self.final_norm(x)
        ## Output Logits
        logits = self.out_head(x) ## emb_dim x vocab_size
        return logits
    
    ## Text to Token IDs
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(
        text,
        allowed_special={'<|endoftext|>'}
        )
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())

def train_model_simple(model, train_loader, val_loader,
                       optimizer, device, num_epochs,
                       eval_freq, eval_iter,
                       start_context, tokenizer
                       ):
    train_losses, val_losses = [], []
    ## for every epoch
    for epoch in range(num_epochs):
        ## set model to training mode
        model.train()
        ## loop over training batch
        for input_batch, target_batch in train_loader:
            ## reset gradients
            optimizer.zero_grad()
            ## compute loss
            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )
            ## backpropagation
            loss.backward()
            ## update model weights
            optimizer.step()
            
            generate_and_print_samples(
                model, tokenizer, device, start_context
                )
    return train_losses, val_losses
    
def generate_and_print_samples(model, tokenizer, device, start_context):
    model.eval()
    
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model,
            idx=encoded,
            max_new_tokens=50,
            context_size=context_size
        )
    
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))
    
    model.train()
    
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    
    logits = model(input_batch)
    
    ## (y^ - y)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        target_batch.flatten()
    )
    return loss

def generate_text_simple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens): ## max_new_tokens = answer length
        ## idx_cond = batch size, last 1024 words. 
        idx_cond = idx[:, -context_size:] ## context size = words that effect next words
        ##[: = words in sentance
        
        ## idx.shape = batch size, context size, emb_dimentions
        ## batch size = input
        ## context size = number of words in sentance
        with torch.no_grad(): ## do not update weights
            logits = model(idx_cond)
        
        ## all batches, last element, all vocab dimensions
        ## 2-d array of logits
        logits = logits[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        ## index of the highest probability
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)
        ## add new word to idx
        idx = torch.cat((idx, idx_next), dim=1)
    return idx

tokenizer = tiktoken.get_encoding("gpt2")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_ratio = 0.90

split_idx = int(train_ratio * len(raw_text))

train_data = raw_text[:split_idx]
val_data = raw_text[split_idx:]

train_loader = create_dataloader_v1(
    train_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

val_loader = create_dataloader_v1(
    val_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0
)

torch.manual_seed(42)

model = GPTModel(GPT_CONFIG_124M)
model.to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0004,
    weight_decay=0.1
)

num_epochs = 100
    
train_losses, val_losses = train_model_simple(
    model, train_loader, val_loader,
    optimizer, device,
    num_epochs=num_epochs,
    eval_freq=5,
    eval_iter=5,
    start_context="Shamir wants to eat rice",
    tokenizer=tokenizer
)
