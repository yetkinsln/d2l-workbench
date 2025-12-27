# -*- coding: utf-8 -*-
"""
Created on Tue Dec 23 14:47:57 2025

@author: Yetkin
"""

import matplotlib.pyplot as plt
import torch

def show_images(imgs, num_rows, num_cols, titles=None, scale=1.5):
    """
    imgs: list veya tensor (H, W, C) ya da (H, W)
    num_rows: satır sayısı
    num_cols: sütun sayısı
    titles: başlık listesi (opsiyonel)
    scale: figür ölçeği
    """
    figsize = (num_cols * scale, num_rows * scale)
    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    axes = axes.flatten() if num_rows * num_cols > 1 else [axes]

    for i, (ax, img) in enumerate(zip(axes, imgs)):
        if torch.is_tensor(img):
            img = img.detach().cpu().numpy()

        ax.imshow(img)
        ax.axis("off")

        if titles is not None:
            ax.set_title(titles[i])

    return axes
