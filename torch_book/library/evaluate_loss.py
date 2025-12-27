# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 13:05:08 2025

@author: Yetkin
"""

import torch

def evaluate_loss(net, data_iter, loss):
    """Evaluate the loss of a model on the given dataset."""
    metric_loss = 0.
    metric_count = 0

    for X, y in data_iter:
        y_hat = net(X)
        l = loss(y_hat, y)
        
        # Toplam loss birikimi
        metric_loss += l.sum().item()
        
        # Kaç örnek kullanıldığını say
        metric_count += y.numel()

    return metric_loss / metric_count
