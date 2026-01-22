# takes data input and transforms it into batch sizes for Torch transformers

import torch

with open('data/input.txt', "r", encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = { ch:i for i,ch in enumerate(chars) } # String to Integer
itos = { i:ch for i,ch in enumerate(chars) } # Integer to String

encode = lambda s: [stoi[c] for c in s] # creates list of integers from string
decode = lambda l: ''.join([itos[i] for i in l]) #creates a string from list of integers

print(f"Vocabulary Size: {vocab_size}")
print(f"Vocab: {''.join(chars)}")

data = torch.tensor(encode(text), dtype=torch.long)

split = .9
n = int(split * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split, block_size=8, batch_size=4, device='cpu'):
    data_source = train_data if split == 'train' else val_data
    
    ix = torch.randint(len(data_source) - block_size, (batch_size,)) #generate random batch size positions in the data
    
    x = torch.stack([data_source[i:i+block_size] for i in ix]) #torch transformer wants 2D matrix
    
    y = torch.stack([data_source[i+1:i+block_size+1] for i in ix]) #predict next token
    
    x, y = x.to(device), y.to(device)
    return x, y

if __name__ == "__main__":
    # cuda check 
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Running on: {device}")

    xb, yb = get_batch('train', block_size=8, batch_size=4, device=device)
    
    print("\nINPUT (x) - Shape:", xb.shape)
    print(xb)
    print("\nTARGET (y) - Shape:", yb.shape)
    print(yb)
    
    print("\n--- Interpreting the Data ---")
    print(f"When input is {xb[0,0]} ('{decode([xb[0,0].item()])}'), target is {yb[0,0]} ('{decode([yb[0,0].item()])}')")

