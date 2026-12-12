import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader
import re
import urllib.request

class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        tokens = re.split(r'([,.?_!"()\']|--|\s)', text)
        tokens = [t.strip() for t in tokens if t.strip()]
        ids = [self.str_to_int[s] for s in tokens]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text

class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}
        
    def encode(self, text):
        tokens = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        tokens = [item.strip() for item in tokens if item.strip()]
        tokens = [item if item in self.str_to_int else "<|unk|>" for item in tokens]
        ids = [self.str_to_int[s] for s in tokens]
        return ids
        
    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
        return text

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

def main():
    url = ("https://raw.githubusercontent.com/shamirtowsif/"
    "machinelearningclass/refs/heads/main/the-verdict.txt")

    file_path = "the-verdict.txt"
    urllib.request.urlretrieve(url, file_path)

    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    tokens = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
    tokens = [item.strip() for item in tokens if item.strip()]

    tokens = sorted(set(tokens))
    vocab = {token: integer for integer, token in enumerate(tokens)}

    tokenizer = SimpleTokenizerV1(vocab)
    text = "do you like tea?"
    tokenizer.encode(text)
    
    tokens.extend(["<|endoftext|>", "<|unk|>"])
    vocab = {token: index for index, token in enumerate(tokens)}

    tokenizer = SimpleTokenizerV2(vocab)
    text = "Hello, do you like tea?"
    print(tokenizer.encode(text))
    
    text = "Akwirw ier"
    ids = tokenizer.encode(text)
    print(ids)
    
    for i in ids:
        print(i, "->", tokenizer.decode([i]))

    print(tokenizer.decode(ids))

    max_length = 4
    dataloader = create_dataloader_v1(
        raw_text,
        batch_size=8,
        max_length=max_length,
        stride=4,
        shuffle=False
    )
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)
    print("Inputs:\n", inputs)
    print("\nTargets:\n", targets)
    
    vocab_size = 50257 # GPT-2 vocab size
    embedding_dim = 256
    token_embedding_layer = torch.nn.Embedding(vocab_size, embedding_dim)
    token_embeddings = token_embedding_layer(inputs)
    print(token_embeddings.shape)
    
    context_length = max_length
    pos_embedding_layer = torch.nn.Embedding(context_length, embedding_dim)
    positions = torch.arange(context_length)
    pos_embeddings   = pos_embedding_layer(positions)
    print(pos_embeddings.shape)
    
    input_embeddings = token_embeddings + pos_embeddings
    print(input_embeddings.shape)
    
main()