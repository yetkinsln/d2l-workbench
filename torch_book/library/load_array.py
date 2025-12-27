# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 12:25:22 2025

@author: Yetkin
"""

from torch.utils import data

def load_array(data_arrays, batch_size, is_train=True):
    """d2l.load_array fonksiyonunun aynısıdır.
       data_arrays: (features, labels) şeklinde tuple
    """
    dataset = data.TensorDataset(*data_arrays)
    return data.DataLoader(dataset, batch_size, shuffle=is_train)
