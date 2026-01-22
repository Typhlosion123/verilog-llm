import torch
import torch.nn as nn
from torch.nn import functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class SingleAttentionHeadModel(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size, head_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        
        self.sa_head = Head(head_size, n_embd, block_size)
    
        self.lm_head = nn.Linear(head_size, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        
        tok_emb = self.token_embedding_table(idx) # (B, T, n_embd)
        
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T, n_embd)
        
        x = tok_emb + pos_emb # (B, T, n_embd)
        
        x = self.sa_head(x) # (B, T, head_size)
        
        logits = self.lm_head(x) # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens): #u alr know what idx is
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

class Head(nn.Module):
    def __init__(self, head_size, n_embd, block_size):
        super().__init__()
        # Troject input into Q, K, V
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape # Batch, Time, Channels (Embedding Size)
        
        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * (C ** -0.5) # Scale by sqrt(head_size)
        
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        
        # 4. SOFTMAX
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        
        v = self.value(x)
        out = wei @ v
        
        return out