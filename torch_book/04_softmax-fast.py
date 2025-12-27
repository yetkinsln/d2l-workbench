# -*- coding: utf-8 -*-
"""
Created on Sun Dec  7 17:18:32 2025

@author: Yetkin
"""

# -*- coding: utf-8 -*-
import torch
from torch import nn
from library.load_mnist import load_data_fashion_mnist

# -----------------------
# Data
# -----------------------
batch_size = 256
train_iter, test_iter = load_data_fashion_mnist(batch_size)

num_inputs = 784
num_outputs = 10

# -----------------------
# Model (Otomatik Softmax + Linear)
# CrossEntropyLoss içten softmax yapar, o yüzden softmax yazmıyoruz!
# -----------------------
net = nn.Sequential(
    nn.Flatten(),
    nn.Linear(num_inputs, num_outputs)
)

# Parametreleri initialize et (isteğe bağlı)
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.01)

net.apply(init_weights)

# -----------------------
# Loss + Optimizer
# -----------------------
loss = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)

# -----------------------
# Accuracy hesaplama
# -----------------------
def accuracy(y_hat, y):
    pred = y_hat.argmax(1)
    return (pred == y).type(torch.float).sum().item()

# -----------------------
# Evaluate test accuracy
# -----------------------
def evaluate_accuracy(net, data_iter):
    acc_sum = 0
    n = 0
    with torch.no_grad():
        for X, y in data_iter:
            acc_sum += accuracy(net(X), y)
            n += y.numel()
    return acc_sum / n

# -----------------------
# Train 1 epoch
# -----------------------
def train_epoch(net, train_iter, loss, optimizer):
    net.train()
    train_loss, train_acc, n = 0, 0, 0

    for X, y in train_iter:
        y_hat = net(X)
        l = loss(y_hat, y)

        optimizer.zero_grad()   # grad sıfırla
        l.backward()            # backward otomatik
        optimizer.step()        # parametre güncelle

        train_loss += l.item() * y.numel()
        train_acc += accuracy(y_hat, y)
        n += y.numel()

    return train_loss / n, train_acc / n

# -----------------------
# Full training
# -----------------------
def train(net, train_iter, test_iter, loss, optimizer, num_epochs=5):
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(net, train_iter, loss, optimizer)
        test_acc = evaluate_accuracy(net, test_iter)

        print(f"Epoch {epoch+1}: "
              f"train loss {train_loss:.4f}, "
              f"train acc {train_acc:.4f}, "
              f"test acc {test_acc:.4f}")

# -----------------------
# Run training
# -----------------------
train(net, train_iter, test_iter, loss, optimizer, num_epochs=5)
