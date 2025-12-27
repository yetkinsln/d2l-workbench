# -*- coding: utf-8 -*-
"""
Created on Thu Dec 18 20:19:08 2025

@author: Yetkin
"""

import torch
import torch.nn.functional as F

def masked_softmax(X, valid_lens):
    """
    X: (..., seq_len) şeklinde tensor
    valid_lens: 1D veya 2D tensor
    """
    if valid_lens is None:
        return F.softmax(X, dim=-1)

    # X'in şeklini sakla
    shape = X.shape

    # X'i 2 boyuta indir: (toplam_satır, seq_len)
    X = X.reshape(-1, shape[-1])

    # valid_lens'i X ile hizala
    if valid_lens.dim() == 1:
        valid_lens = valid_lens.repeat_interleave(shape[1])
    else:
        valid_lens = valid_lens.reshape(-1)

    # Maske oluştur
    max_len = X.size(1)
    mask = torch.arange(max_len, device=X.device)[None, :] < valid_lens[:, None]

    # Maskelenen yerlere çok büyük negatif değer ver
    X[~mask] = -1e6

    # Softmax uygula ve eski şekline döndür
    return F.softmax(X.reshape(shape), dim=-1)
