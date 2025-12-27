# -*- coding: utf-8 -*-
"""
Created on Wed Dec 10 12:41:23 2025

@author: Yetkin
"""

import torch
from torch import nn



def corr2d(X,K): #@save
    """2 boyutluçaprazkorelasyonuhesapla."""
    h,w = K.shape
    Y = torch.zeros((X.shape[0]-h +1, X.shape[1]-w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i,j] = (X[i:i+ h,j:j + w] *K).sum()
    return Y
    
X =torch.tensor([[0.0, 1.0,2.0],[3.0, 4.0, 5.0],[6.0, 7.0,8.0]]).to(device='cuda')
K =torch.tensor([[0.0, 1.0],[2.0, 3.0]]).to(device='cuda')
print(corr2d(X,K))



class Conv2D(nn.Module):
    
    def __init__(self, kernel_size):
        
        super().__init__()
        self.weight = nn.Parameter(torch.rand(kernel_size))
        self.bias = nn.Parameter(torch.zeros(1))
        
        
    def forward(self, x):
        
        return corr2d(x, self.weight) + self.bias