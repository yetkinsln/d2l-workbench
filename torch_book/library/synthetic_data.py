# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 12:47:22 2025

@author: Yetkin
"""

import torch

def synthetic_data(w, b, num_examples):
    """Generate y = Xw + b + noise."""
    # X: num_examples x len(w)
    X = torch.normal(0, 1, (num_examples, len(w)))
    # noise: normal dağılımlı rastgele küçük hata
    noise = torch.normal(0, 0.01, (num_examples, 1))
    # y = Xw + b + noise
    y = torch.matmul(X, w.reshape(-1, 1)) + b + noise
    return X, y
