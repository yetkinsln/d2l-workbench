# -*- coding: utf-8 -*-
"""
Created on Sun Dec  7 11:58:40 2025

@author: Yetkin
"""

import torch
from torch.utils.data import TensorDataset, DataLoader

X = torch.rand(128,2)

w_true = torch.rand(X.shape[1])
b_true = torch.rand(1)


y = torch.matmul(X,w_true) + b_true + torch.rand(X.shape[0])*0.01

dataset = TensorDataset(X,y)
batch_size = 16
loader = DataLoader(dataset, batch_size=batch_size,shuffle=True)

weights = torch.zeros(X.shape[1],requires_grad=True)
bias = torch.zeros(1,requires_grad=True)


num_epochs = 100
lr = 0.3


for i in range(num_epochs):
 for x_batch, y_batch in loader:
    loss = (((torch.matmul(x_batch,weights) + bias) - y_batch)**2).mean()
    print(f'iter {i} - loss {loss}')
    
    loss.backward()
    
    with torch.no_grad():
        
        weights -= lr*weights.grad
        bias -= lr*bias.grad
        
    weights.grad.zero_()
    bias.grad.zero_()
    
print("True W:", w_true)
print("Learned W:", weights)
print("True b:", b_true)
print("Learned b:", bias)
