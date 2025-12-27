# -*- coding: utf-8 -*-
"""
Created on Fri Dec 19 14:30:51 2025

@author: Yetkin
"""

import torch
from torch import nn

class AttentionDecoder(nn.Module):
    """Dikkat mekanizması kullanan Decoder için temel sınıf."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def init_state(self, enc_outputs, *args):
        raise NotImplementedError

    def forward(self, X, state):
        raise NotImplementedError

    @property
    def attention_weights(self):
        raise NotImplementedError
