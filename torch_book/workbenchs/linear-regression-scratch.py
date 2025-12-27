# -*- coding: utf-8 -*-
"""
Created on Sun Nov 30 14:13:12 2025

@author: Yetkin
"""

import torch
from torch.utils import data
from torch import nn


X = torch.randn(100,2)

w1,w2,b1 = torch.rand(1),torch.rand(1),torch.rand(1)*5
w_true = torch.tensor([w1.item(), w2.item()])
y = torch.matmul(X, w_true) + b1 + torch.randn(100) * 0.1

def load_array(data_arrays, batch_size):
    
    dataset = data.TensorDataset(*data_arrays)
    return data.DataLoader(dataset, batch_size, shuffle = True)

batch_size = 10
data_iter = load_array([X,y], batch_size)

"""
Torch
"""


net = nn.Sequential(nn.Linear(2,1))
net[0].weight.data.normal_(0,0.01)
net[0].bias.data.fill_(0)

loss = nn.MSELoss()

num_epochs, lr = 10, 0.03

trainer = torch.optim.SGD(net.parameters(),lr=lr)

for epoch in range(num_epochs):
    
    for X, y in data_iter:
        l = loss(net(X),y)
        trainer.zero_grad()
        l.backward()
        trainer.step()
    l = loss(net(X), y)
    print(f'donem {epoch + 1}, kayip {l:f}')



""""
Scratch
"""
# def f(X,w,b):
    
#     return torch.matmul(X,w) + b


# def error(y, y_hat):
    
#     return ((y-y_hat)**2)/2

# def sgd(params, lr):
    
#     with torch.no_grad():
        
#         for param in params:
            
#             param-=lr*param.grad
#             param.grad.zero_()

# lr = 0.05
# num_epochs = 10
# w = torch.zeros(X.shape[1], requires_grad=True)

# b = torch.zeros(1, requires_grad=True)


# for epoch in range(num_epochs):
    
#     for xi,yi in zip(X,y):
        
#         yhat = f(xi,w,b)
#         e = error(yhat,yi)
#         e.backward()
#         sgd([w,b],lr)
#     with torch.no_grad():
#         train_l = error(f(X,w,b),y)
#         print(f'epoch {epoch + 1}, loss {float(train_l.mean()):f}')


# print("\n--- Final Parameters ---")
# print(f"Learned w: {w.data}")
# print(f"Learned b: {b.item():.4f}")
# print(f"True w:    {w_true.data}")
# print(f"True b:    {b1.item():.4f}")    