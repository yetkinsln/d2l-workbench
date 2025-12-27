# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 15:02:53 2025

@author: Yetkin
"""

import torch
from torch import nn
from library.load_mnist import load_data_fashion_mnist


def evaluate_accuracy_gpu(net, data_iter):
    """Evaluate accuracy on GPU or CPU."""
    if isinstance(net, nn.Module):
        net.eval()  # evaluation mode

    metric = [0.0, 0.0]  # correct, total

    with torch.no_grad():
        for X, y in data_iter:
            y_hat = net(X)
            preds = y_hat.argmax(dim=1)
            metric[0] += (preds == y).sum().item()
            metric[1] += y.numel()

    return metric[0] / metric[1]

def train_ch3(net, train_iter, test_iter, loss, num_epochs, updater):
    """Chapter 3: Training loop (D2L-style)"""
    
    for epoch in range(num_epochs):
        # Eğitim istatistikleri
        metric = [0.0, 0.0]   # metric[0] = toplam kayıp, metric[1] = toplam örnek sayısı

        net.train()   # train mode (dropout, batchnorm vs. etkinleşir)

        for X, y in train_iter:
            # --- 1. Forward pass ---
            y_hat = net(X)
            l = loss(y_hat, y)

            # --- 2. Backward pass ---
            if isinstance(updater, torch.optim.Optimizer):
                # PyTorch optimizer kullanılıyorsa
                updater.zero_grad()
                l.mean().backward()
                updater.step()
            else:
                # Manuel güncelleyici (D2L stil)
                l.sum().backward()
                updater(X.shape[0])

            # --- 3. İstatistikleri güncelle ---
            metric[0] += l.sum().item()     # toplam eğitim kaybı
            metric[1] += y.numel()          # toplam örnek sayısı

        # Epoch sonunda test accuracy hesapla
        test_acc = evaluate_accuracy_gpu(net, test_iter)
        train_loss = metric[0] / metric[1]

        print(f"Epoch {epoch+1}: Train loss {train_loss:.4f}, Test acc {test_acc:.3f}")



dropout1, dropout2 = 0.2, 0.5
net = nn.Sequential(nn.Flatten(),
                    nn.Linear(784, 256),
                    nn.ReLU(),
                    nn.Dropout(dropout1),
                    nn.Linear(256, 256),
                    nn.ReLU(),
                    nn.Dropout(dropout2),
                    nn.Linear(256, 10))

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, std=0.01)
net.apply(init_weights)


num_epochs, lr, batch_size = 10, 0.5, 256
loss = nn.CrossEntropyLoss(reduction='none')
train_iter, test_iter = load_data_fashion_mnist(batch_size)
trainer = torch.optim.SGD(net.parameters(), lr=lr)
train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)































