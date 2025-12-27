# -*- coding: utf-8 -*-
"""
Created on Sun Dec  7 18:29:55 2025

@author: Yetkin
"""

import torch
from torch import nn
from library.load_mnist import load_data_fashion_mnist

import importlib

module = importlib.import_module('03_softmax-scratch')
train_ch3 = getattr(module, 'train_ch3')




batch_size = 256


train_iter, test_iter = load_data_fashion_mnist(batch_size)


num_inputs, num_outputs, num_hiddens,num_hiddens2 = 784,10,256,128

W1 = nn.Parameter(torch.randn(
num_inputs, num_hiddens, requires_grad=True) * 0.01)
b1 = nn.Parameter(torch.zeros(num_hiddens, requires_grad=True))
W2 = nn.Parameter(torch.randn(
num_hiddens, num_hiddens2, requires_grad=True) * 0.01)
b2 = nn.Parameter(torch.zeros(num_hiddens2, requires_grad=True))
W3 = nn.Parameter(torch.randn(
num_hiddens2, num_outputs, requires_grad=True) * 0.01)
b3 = nn.Parameter(torch.zeros(num_outputs, requires_grad=True))

params = [W1, b1, W2, b2,W3,b3]



def relu(X):
    
    a = torch.zeros_like(X)
    return torch.max(X,a)

def net(X):
    
    X = X.reshape((-1,num_inputs))
    H = X@W1 + b1
    H2 = relu(H@W2 + b2)
    return (H2@W3 + b3)


loss = nn.CrossEntropyLoss(reduction='none')
num_epochs,lr=10, 0.25
updater = torch.optim.SGD(params, lr=lr)
train_ch3(net, train_iter, test_iter,loss, num_epochs, updater)