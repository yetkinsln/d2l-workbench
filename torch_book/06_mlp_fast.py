# -*- coding: utf-8 -*-
"""
Created on Sun Dec  7 18:51:46 2025

@author: Yetkin
"""
import torch
from torch import nn
import importlib
from library.load_mnist import load_data_fashion_mnist

module = importlib.import_module('03_softmax-scratch')
train_ch3 = getattr(module, 'train_ch3')


net = nn.Sequential(nn.Flatten(),
                    nn.Linear(784, 256),
                    nn.ReLU(),
                    nn.Linear(256,10))



def init_weights(m):
    
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, std=0.01)
        
net.apply(init_weights)


batch_size, lr, num_epochs = 256, 0.1, 10
loss = nn.CrossEntropyLoss(reduction='none')
trainer = torch.optim.SGD(net.parameters(), lr=lr)

train_iter, test_iter = load_data_fashion_mnist(batch_size)

train_ch3(net,train_iter, test_iter, loss, num_epochs, trainer)