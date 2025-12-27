# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 12:33:47 2025

@author: Yetkin
"""

import torch

def train_epoch_ch3(net, train_iter, loss, updater):
    """Bir epoch boyunca modeli eğitir (d2l.train_epoch_ch3 davranışı)."""
    
    # Eğitim modu
    net.train()
    
    # Toplam kayıp ve doğru tahmin sayısı
    metric = [0.0, 0.0, 0.0]  
    # metric[0] = toplam kayıp
    # metric[1] = doğru tahmin sayısı
    # metric[2] = toplam örnek sayısı

    for X, y in train_iter:
        # İleri yayılım
        y_hat = net(X)
        l = loss(y_hat, y)

        # Geri yayılım
        if hasattr(updater, 'zero_grad'):
            # PyTorch optimizer
            updater.zero_grad()
            l.mean().backward()
            updater.step()
        else:
            # Manuel updater (SGD gibi)
            l.sum().backward()
            updater(X.shape[0])

        # Kayıp güncelle
        metric[0] += float(l.sum())
        # Doğru tahmin sayısı
        metric[1] += float((y_hat.argmax(dim=1) == y).sum())
        # Toplam örnek
        metric[2] += y.numel()

    # Ortalama kayıp, doğru tahmin sayısı
    return metric[0] / metric[2], metric[1] / metric[2]
