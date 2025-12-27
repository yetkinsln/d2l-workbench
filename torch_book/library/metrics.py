# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 12:13:46 2025

@author: Yetkin
"""

import torch

class Accumulator:
    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self):
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
    
    




def accuracy(y_hat, y): #@save
    """Compute the number of correct predictions."""
    
    # y_hat'ın boyutunu kontrol etme: Eğer y_hat'ın son boyutu 1'den büyükse (yani sınıf skorları içeriyorsa),
    # en yüksek skora sahip sınıfı tahmin olarak seçeriz.
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        
        # En yüksek olasılığa sahip sınıf indeksini (tahmini sınıfı) bulur
        # argmax(axis=1) işlemi, her örnek için en yüksek logit/olasılığın indeksini verir.
        # keepdim=False varsayılır (d2l genellikle bu varsayımla çalışır).
        y_hat = y_hat.argmax(axis=1) 
        
    # Tahminlerin veri tipini, etiketlerin veri tipine (genellikle Long/int) dönüştürür
    cmp = y_hat.type(y.dtype) == y
    
    # 'cmp' tensöründeki doğru (True) tahmin sayısını döndürür. 
    # True -> 1, False -> 0 olduğu için, toplam, doğru tahmin sayısını verir.
    return cmp.sum()

def evaluate_accuracy_gpu(net, data_iter, device=None):
    """Modelin doğruluğunu bir veri kümesi üzerinde GPU kullanarak hesaplar."""
    if isinstance(net, torch.nn.Module):
        net.eval()  # Modeli değerlendirme moduna al (dropout ve batchnorm'u etkiler)
        if not device:
            # Modelin parametrelerinin bulunduğu ilk cihazı belirle
            device = next(iter(net.parameters())).device
    
    # Doğru tahmin sayısı ve toplam örnek sayısını tutmak için sayaçlar
    # Accumulator d2l kütüphanesinde tanımlı bir yardımcı sınıftır
    metric = Accumulator(2) 
    
    with torch.no_grad():
        for X, y in data_iter:
            # Veriyi modele uygun cihaza taşı
            if isinstance(X, list):
                # BERT gibi bazı modellerde X birden fazla girdi içerebilir
                X = [x.to(device) for x in X]
            else:
                X = X.to(device)
            y = y.to(device)
            
            # Doğru tahminlerin sayısını topla
            metric.add(accuracy(net(X), y), y.numel())
            
    return metric[0] / metric[1]