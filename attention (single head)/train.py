import torch
from data_loader import get_batch, vocab_size, decode
from model import SingleAttentionHeadModel

batch_size = 32
block_size = 8
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
device = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Device being trained on: {device}")

model = SingleAttentionHeadModel(vocab_size)
model = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), learning_rate)

for iter in range(max_iters):
    if iter % eval_interval == 0:
        xb, yb = get_batch('train', block_size, batch_size, device)
        logits, loss = model(xb, yb)
        print(f"Step: {iter}, LOSS: {loss.item():.4f}")
    xb, yb = get_batch('train', block_size, batch_size, device)

    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()
    optimizer.step()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
generated_ids = model.generate(context, max_new_tokens=500)

# Convert integers back to string and print
print("\n--- Garbage verilog ---")
print(decode(generated_ids[0].tolist()))

