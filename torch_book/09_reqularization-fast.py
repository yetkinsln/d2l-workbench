# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 13:11:02 2025

@author: Yetkin
"""

import torch
from torch import nn
from library.load_array import load_array
from library.synthetic_data import synthetic_data
from library.Animator import Animator
from library.evaluate_loss import evaluate_loss



n_train,n_test, num_inputs, batch_size = 20,100,200,5

true_w, true_b = torch.ones((num_inputs, 1))* 0.01, 0.05

train_data = synthetic_data(true_w, true_b, n_train)
train_iter = load_array(train_data, batch_size)

test_data = synthetic_data(true_w, true_b, n_test)
test_iter = load_array(train_data, batch_size, is_train=False)

def train_concise(wd):
    
    net = nn.Sequential(nn.Linear(num_inputs,1))
    
    for param in net.parameters():
        
        param.data.normal_()
        
    loss = nn.MSELoss(reduction='none')
    num_epochs, lr = 100, 0.003
    
    trainer = torch.optim.SGD([{"params":net[0].weight,'weight_decay': wd},
                               {"params":net[0].bias}],lr=lr)
    
    animator = Animator(xlabel='epochs', ylabel='loss', yscale='log',
                         xlim=[5, num_epochs], legend=['train', 'test'])
    
    
    for epoch in range(num_epochs):
        
        
        for X,y in train_iter:
            trainer.zero_grad()
            l = loss(net(X), y)
            l.mean().backward()
            trainer.step()
            
            
        if (epoch + 1) % 5 == 0:
            animator.add(epoch + 1, (evaluate_loss(net, train_iter, loss),
            evaluate_loss(net, test_iter, loss)))
    print(' w\'nin L2 normu:', net[0].weight.norm().item())
    
    
    
    
train_concise(3)
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    