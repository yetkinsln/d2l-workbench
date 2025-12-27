# -*- coding: utf-8 -*-
"""
Created on Wed Dec 10 13:38:54 2025

@author: Yetkin
"""

import torch
from torch import nn
from library.Animator import Animator
from library.metrics import accuracy, evaluate_accuracy_gpu, Accumulator
from library.Timer import Timer

# Gerekli yardımcı fonksiyonları d2l'den içe aktarır
# Burada d2l modülünün kurulu olduğunu varsayıyoruz.
# Eğer kurulu değilse, yukarıda yazdığınız accuracy ve evaluate_accuracy_gpu'yu kullanabiliriz.

def train_ch6(net, train_iter, test_iter, num_epochs, lr, device):
    """Train a model with a GPU (defined in Chapter 6/7 of D2L)."""
    
    # 1. Optimizasyon algoritmasını tanımlama
    # d2l kitabında genellikle SGD (Stochastic Gradient Descent) kullanılır.
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    
    # 2. Kayıp fonksiyonunu (Loss Function) tanımlama
    # Genellikle Çapraz Entropi (Cross-Entropy Loss) kullanılır.
    loss = nn.CrossEntropyLoss()
    
    # 3. Modelin belirlenen cihaza (GPU/CPU) taşınması
    net.to(device)
    
    # 4. İlerleme görselleştiricinin başlatılması
    # d2l.Animator, kayıp ve doğruluğun grafiklerini çizmek için kullanılır.
    animator = Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=['train loss', 'train acc', 'test acc'])
    
    # 5. Toplam eğitim süresinin başlatılması (kronometre)
    timer, num_batches = Timer(), len(train_iter)
    
    # --- Eğitim Döngüsü (Epochlar) ---
    for epoch in range(num_epochs):
        
        # 6. Eğitim moduna geçme (Dropout, BatchNorm gibi katmanlar aktif)
        net.train()
        
        # 7. Metrikleri toplamak için Accumulator nesnesi
        # metric[0]: Kayıp toplamı, metric[1]: Doğru tahmin toplamı, metric[2]: Örnek toplamı
        metric = Accumulator(3)
        
        # --- Mini-Yığın Döngüsü ---
        for i, (X, y) in enumerate(train_iter):
            timer.start()
            
            # Veri ve etiketleri cihaza taşıma
            X, y = X.to(device), y.to(device)
            
            # 8. İleri Yayılım (Forward Pass)
            y_hat = net(X)
            l = loss(y_hat, y) # Kaybı hesaplama
            
            # 9. Geriye Yayılım ve Optimizasyon
            optimizer.zero_grad() # Gradyanları sıfırlama
            l.backward()          # Geriye yayılım (Gradyanları hesaplama)
            optimizer.step()      # Parametreleri güncelleme
            
            # 10. Metrikleri Güncelleme
            with torch.no_grad():
                metric.add(l * X.shape[0], accuracy(y_hat, y), X.shape[0])
            timer.stop()
            
            # 11. İlerleme Görselleştirme (Her birkaç mini-yığından sonra)
            train_loss = metric[0] / metric[2] # Ortalama Kayıp
            train_acc = metric[1] / metric[2]  # Eğitim Doğruluğu
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (train_loss, train_acc, None))
                
        # 12. Değerlendirme (Test Doğruluğu)
        # Daha önce yazdığınız evaluate_accuracy_gpu fonksiyonunu kullanırız.
        test_acc = evaluate_accuracy_gpu(net, test_iter, device) 
        animator.add(epoch + 1, (None, None, test_acc))
        
    # --- Eğitim Sonu Raporu ---
    print(f'Loss {train_loss:.3f}, Train Acc {train_acc:.3f}, Test Acc {test_acc:.3f}')
    print(f'{metric[2] / timer.sum():.1f} examples/sec on {str(device)}')