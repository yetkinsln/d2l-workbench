# -*- coding: utf-8 -*-
"""
Created on Fri Dec 19 15:24:04 2025

@author: Yetkin
"""

import torch
from torch import nn
from tqdm import tqdm


def train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, device):
    net.to(device)

    for epoch in range(num_epochs):
        net.train()
        train_loss_sum = 0.0
        train_acc_sum = 0.0
        n = 0

        for X, y in tqdm(train_iter, desc=f"Epoch {epoch+1}"):
            X, y = X.to(device), y.to(device)

            trainer.zero_grad()

            y_hat = net(X)
            l = loss(y_hat, y)
            l.mean().backward()
            trainer.step()

            train_loss_sum += l.sum().item()
            train_acc_sum += (y_hat.argmax(dim=1) == y).sum().item()
            n += y.numel()

        train_loss = train_loss_sum / n
        train_acc = train_acc_sum / n

        test_acc = evaluate_accuracy_gpu(net, test_iter, device)

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Test Acc: {test_acc:.4f}"
        )
        
@torch.no_grad()
def evaluate_accuracy_gpu(net, data_iter, device):
    net.eval()
    correct = 0
    total = 0

    for X, y in data_iter:
        X, y = X.to(device), y.to(device)
        y_hat = net(X)
        correct += (y_hat.argmax(dim=1) == y).sum().item()
        total += y.numel()

    return correct / total
