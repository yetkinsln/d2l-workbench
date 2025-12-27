# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 13:06:56 2025

@author: Yetkin
"""

import torch

def sgd(params, lr, batch_size):
    """Minibatch stochastic gradient descent."""
    with torch.no_grad():
        for param in params:
            # param.grad: gradient
            # lr / batch_size: minibatch learning rate scaling
            param -= lr * param.grad / batch_size
            param.grad.zero_()
