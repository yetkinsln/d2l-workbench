# -*- coding: utf-8 -*-
"""
Created on Fri Dec 19 14:24:40 2025

@author: Yetkin
"""

import torch
from torch import nn

class Encoder(nn.Module):
    """Encoder-Decoder mimarilerinde Encoder için temel sınıf."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def forward(self, X, *args):
        raise NotImplementedError
