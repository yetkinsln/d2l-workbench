# -*- coding: utf-8 -*-
"""
Created on Thu Dec 18 12:54:14 2025

@author: Yetkin
"""

import torch

x_train = torch.tensor([1., 2., 3., 4., 5.])
y_train = torch.tensor([2., 4., 6., 8., 10.])


x_query = torch.tensor(3.2)


log_sigma = torch.tensor(0.0, requires_grad=True)


def attention_weights(x_query, x_train, log_sigma):
    sigma = torch.exp(log_sigma)
    scores = - (x_query - x_train) ** 2 / (2 * sigma ** 2)
    weights = torch.softmax(scores, dim=0)
    return weights


def attention_pooling(x_query, x_train, y_train, log_sigma):
    weights = attention_weights(x_query, x_train, log_sigma)
    return torch.sum(weights * y_train)


y_true = torch.tensor(6.4)  # 3.2 → 6.4


epoch = 100
lr = 0.01

for i in range(epoch):
    
    loss = (attention_pooling(x_query, x_train, y_train, log_sigma) - y_true) ** 2
    loss.backward()
    with torch.no_grad():
        log_sigma -= lr*log_sigma.grad
    log_sigma.grad.zero_()
    print(f'epoch: {i} - loss: {loss}')



print(log_sigma.item())