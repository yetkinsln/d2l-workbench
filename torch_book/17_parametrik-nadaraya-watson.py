# -*- coding: utf-8 -*-
"""
Created on Thu Dec 18 13:49:24 2025

@author: Yetkin
"""



import torch
from torch import nn
from library.Animator import Animator



n_train = 50
x_train,_ = torch.sort(torch.rand(n_train)*5)

def f(x):
    
    return 2* torch.sin(x) + x**0.8


y_train = f(x_train) + torch.normal(0.0, 0.5, (n_train,)) # Eğitim çıktıları
x_test = torch.arange(0, 5, 0.1) # Test örnekleri

y_truth = f(x_test) # Test örneklerinin adedi gerçek referans değeri
n_test = len(x_test) # Test örneklerinin adedi



class NWKernelRegression(nn.Module):
    
    def __init__(self, **kwargs):
        
        super().__init__(**kwargs)
        self.w = nn.Parameter(torch.rand((1,), requires_grad=True))
        
        
        
    def forward(self, queries, keys, values):
        
        
        queries = queries.repeat_interleave(keys.shape[1]).reshape((-1, keys.shape[1]))
        self.attention_weights = nn.functional.softmax(-((queries- keys) * self.w)**2 / 2, dim=1)
        return torch.bmm(self.attention_weights.unsqueeze(1),
                         values.unsqueeze(-1)).reshape(-1)
    
    
X_tile = x_train.repeat((n_train, 1))
Y_tile = y_train.repeat((n_train, 1))

keys = X_tile[(1- torch.eye(n_train)).type(torch.bool)].reshape((n_train,-1))
# `values`'in şekli: (`n_train`, `n_train`- 1)
values = Y_tile[(1- torch.eye(n_train)).type(torch.bool)].reshape((n_train,-1))

net = NWKernelRegression()
loss = nn.MSELoss(reduction='none')
trainer = torch.optim.SGD(net.parameters(), lr=0.5)
animator = Animator(xlabel='epoch', ylabel='loss', xlim=[1, 5])

for epoch in range(5):
    trainer.zero_grad()
    l = loss(net(x_train, keys, values), y_train)
    l.sum().backward()
    trainer.step()
    print(f'epoch {epoch + 1}, loss {float(l.sum()):.6f}')
    animator.add(epoch + 1, float(l.sum()))