# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 16:56:27 2025

@author: Yetkin
"""

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x = torch.tensor([1,2,3,4]).to(device)

print(x.device)
