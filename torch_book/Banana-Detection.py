# -*- coding: utf-8 -*-
"""
Created on Tue Dec 23 14:41:04 2025

@author: Yetkin
"""

import os
import pandas as pd
import torch
import torchvision

def read_data_bananas(is_train=True):
    """Muz algılama veri kümesi imgelerini ve etiketlerini okuyun."""
    data_dir = "../data/banana-detection"
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                                                       else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        images.append(torchvision.io.read_image(
        os.path.join(data_dir, 'bananas_train' if is_train else
        'bananas_val', 'images', f'{img_name}')))
        # Burada `target` (hedef), tüm imgelerin aynı muz sınıfına
        # sahip olduğu (sınıf, sol üst x, sol üst y, sağ alt x, sağ alt y)
        # içerir (indeks 0)
        targets.append(list(target))
    return images, torch.tensor(targets).unsqueeze(1) / 256


class BananasDataset(torch.utils.data.Dataset):
    """Muz algılama veri kümesini yüklemek için özelleştirilmiş bir veri kümesi."""
    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
        is_train else f' validation examples'))
    def __getitem__(self, idx):
        return (self.features[idx].float(), self.labels[idx])
    def __len__(self):
        return len(self.features)
    
    
def load_data_bananas(batch_size):
    """Muz algılama veri kümesini yükleyin."""
    train_iter = torch.utils.data.DataLoader(BananasDataset(is_train=True),
    batch_size, shuffle=True)
    val_iter = torch.utils.data.DataLoader(BananasDataset(is_train=False),
    batch_size)
    return train_iter, val_iter



batch_size, edge_size = 32, 256
train_iter, _ = load_data_bananas(batch_size)