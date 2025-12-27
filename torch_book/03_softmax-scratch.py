# -*- coding: utf-8 -*-
"""
Created on Sun Dec  7 14:41:24 2025

@author: Yetkin
"""

import torch
from library.load_mnist import load_data_fashion_mnist

batch_size = 256
train_iter, test_iter = load_data_fashion_mnist(batch_size)

num_inputs = 784
num_outputs = 10

# Parametreler
W = torch.zeros((num_inputs, num_outputs), requires_grad=True)
b = torch.zeros(num_outputs, requires_grad=True)


# -----------------------
#  Softmax
# -----------------------
def softmax(X):
    X_exp = torch.exp(X)
    partition = X_exp.sum(1, keepdim=True)
    return X_exp / partition


# -----------------------
#  Model
# -----------------------
def net(X):
    return softmax(torch.matmul(X.reshape((-1, W.shape[0])), W) + b)


# -----------------------
#  Cross Entropy Loss
# -----------------------
def cross_entropy(y_hat, y):
    return -torch.log(y_hat[range(len(y_hat)), y])


# -----------------------
#  Accuracy
# -----------------------
def accuracy(y_hat, y):
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = y_hat.argmax(axis=1)
    cmp = y_hat.type(y.dtype) == y
    return float(cmp.type(y.dtype).sum())


# -----------------------
#  Evaluate Accuracy
# -----------------------
class Accumulator:
    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self):
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def evaluate_accuracy(net, data_iter):
    with torch.no_grad():
        metric = Accumulator(2)
        for X, y in data_iter:
            metric.add(accuracy(net(X), y), y.numel())
    return metric[0] / metric[1]


# -----------------------
#  Train for 1 epoch
# -----------------------
def train_epoch_ch3(net, train_iter, loss, updater):
    metric = Accumulator(3)   # loss_sum, acc_sum, num_examples

    for X, y in train_iter:
        y_hat = net(X)
        l = loss(y_hat, y)

        # custom updater (manuel SGD)
        if not isinstance(updater, torch.optim.Optimizer):
            l.sum().backward()
            updater(X.shape[0])
        else:
            updater.zero_grad()
            l.mean().backward()
            updater.step()

        metric.add(float(l.sum()), accuracy(y_hat, y), y.numel())

    # DÖNGÜ İÇİNDE return OLMAMALIYDI → düzeltildi
    return metric[0] / metric[2], metric[1] / metric[2]


# -----------------------
#  Main Training
# -----------------------
def train_ch3(net, train_iter, test_iter, loss, num_epochs, updater):
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch_ch3(net, train_iter, loss, updater)
        test_acc = evaluate_accuracy(net, test_iter)

        print(f"Epoch {epoch+1}: "
              f"train loss {train_loss:.4f}, "
              f"train acc {train_acc:.4f}, "
              f"test acc {test_acc:.4f}")


# -----------------------
#  Custom manual SGD
# -----------------------
lr = 0.1

def updater(batch_size):
    """ Manuel SGD updater """
    global W, b
    with torch.no_grad():
        W -= lr * W.grad / batch_size
        b -= lr * b.grad / batch_size
        W.grad.zero_()
        b.grad.zero_()


# -----------------------
#  Training
# -----------------------
train_ch3(net, train_iter, test_iter, cross_entropy, num_epochs=5, updater=updater)
