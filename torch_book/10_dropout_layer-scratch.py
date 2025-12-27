# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 14:39:54 2025

@author: Yetkin
"""

import torch
from torch import nn
from library.load_mnist import load_data_fashion_mnist


def dropout_layer(X, dropout):
    assert 0 <= dropout <= 1
    # Bu durumda tüm elemanlar düşürülür
    if dropout == 1:
        return torch.zeros_like(X)
    # Bu durumda tüm elemanlar tutulur
    if dropout == 0:
        return X
    mask = (torch.rand(X.shape) > dropout).float()
    return mask * X / (1.0- dropout)


num_inputs, num_outputs, num_hiddens1, num_hiddens2 = 784,10,256,256


dropout1, dropout2 = 0.2, 0.5

class Net(nn.Module):
    
    def __init__(self, num_inputs, num_outputs,
                 num_hiddens1, num_hiddens2, is_training= True):
        
        super(Net, self).__init__()
        self.num_inputs = num_inputs
        self.training = is_training
        self.lin1 = nn.Linear(num_inputs, num_hiddens1)
        self.lin2 = nn.Linear(num_hiddens1, num_hiddens2)
        self.lin3 = nn.Linear(num_hiddens2, num_outputs)
        self.relu = nn.ReLU()
        
        
    def forward(self, X):
        H1 = self.relu(self.lin1(X.reshape((-1, self.num_inputs))))
        # Hattan düşürmeyi yalnızca modeli eğitirken kullan
        if self.training == True:
        # İlk tamamen bağlı katmandan sonra bir hattan düşürme katmanı ekle
            H1 = dropout_layer(H1, dropout1)
        H2 = self.relu(self.lin2(H1))
        
        if self.training == True:
            # İkinci tamamen bağlı katmandan sonra bir hattan düşürme katmanı ekle
            H2 = dropout_layer(H2, dropout2)
        out = self.lin3(H2)
        return out
    
    
def evaluate_accuracy_gpu(net, data_iter):
    """Evaluate accuracy on GPU or CPU."""
    if isinstance(net, nn.Module):
        net.eval()  # evaluation mode

    metric = [0.0, 0.0]  # correct, total

    with torch.no_grad():
        for X, y in data_iter:
            y_hat = net(X)
            preds = y_hat.argmax(dim=1)
            metric[0] += (preds == y).sum().item()
            metric[1] += y.numel()

    return metric[0] / metric[1]
   
    


def train_ch3(net, train_iter, test_iter, loss, num_epochs, updater):
    """Chapter 3: Training loop (D2L-style)"""
    
    for epoch in range(num_epochs):
        # Eğitim istatistikleri
        metric = [0.0, 0.0]   # metric[0] = toplam kayıp, metric[1] = toplam örnek sayısı

        net.train()   # train mode (dropout, batchnorm vs. etkinleşir)

        for X, y in train_iter:
            # --- 1. Forward pass ---
            y_hat = net(X)
            l = loss(y_hat, y)

            # --- 2. Backward pass ---
            if isinstance(updater, torch.optim.Optimizer):
                # PyTorch optimizer kullanılıyorsa
                updater.zero_grad()
                l.mean().backward()
                updater.step()
            else:
                # Manuel güncelleyici (D2L stil)
                l.sum().backward()
                updater(X.shape[0])

            # --- 3. İstatistikleri güncelle ---
            metric[0] += l.sum().item()     # toplam eğitim kaybı
            metric[1] += y.numel()          # toplam örnek sayısı

        # Epoch sonunda test accuracy hesapla
        test_acc = evaluate_accuracy_gpu(net, test_iter)
        train_loss = metric[0] / metric[1]

        print(f"Epoch {epoch+1}: Train loss {train_loss:.4f}, Test acc {test_acc:.3f}")

    
    
net = Net(num_inputs, num_outputs, num_hiddens1, num_hiddens2)
        
        
num_epochs, lr, batch_size = 10, 0.5, 256
loss = nn.CrossEntropyLoss(reduction='none')
train_iter, test_iter = load_data_fashion_mnist(batch_size)
trainer = torch.optim.SGD(net.parameters(), lr=lr)
train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        