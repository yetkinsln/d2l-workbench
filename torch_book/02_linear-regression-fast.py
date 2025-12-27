import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
torch.set_printoptions(sci_mode=False)

X = torch.rand(256,2)
w_true = torch.rand(2)
b_true = torch.rand(1)

y = X @ w_true + b_true + torch.rand(X.shape[0])*0.01

dataset = TensorDataset(X, y)
batch_size = 64
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Model
net = nn.Sequential(nn.Linear(2, 1))
net[0].weight.data.normal_(0, 0.01)
net[0].bias.data.fill_(0)

loss = nn.MSELoss()
trainer = torch.optim.SGD(net.parameters(), lr=0.3)

num_epochs = 100
for epoch in range(num_epochs):
    for x_batch, y_batch in loader:

        l = loss(net(x_batch).reshape(batch_size), y_batch) 

        trainer.zero_grad()
        l.backward()
        trainer.step()

    print(f'Epoch {epoch}: loss = {l.item():.6f}')

print("\nTrue W:", w_true)
print("Learned W:", net[0].weight.data.view(-1))
print("True b:", b_true)
print("Learned b:", net[0].bias.data)
