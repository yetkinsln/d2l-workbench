# -*- coding: utf-8 -*-
"""
Created on Mon Dec 15 15:46:28 2025

@author: Yetkin
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

def show_heatmaps(
    matrices,
    xlabel,
    ylabel,
    titles=None,
    figsize=(2.5, 2.5),
    cmap="viridis"
):
    """
    matrices: numpy.ndarray or torch.Tensor
              shape (num_rows, num_cols, height, width)
    """

    # --- TORCH -> NUMPY DÖNÜŞÜMÜ ---
    if isinstance(matrices, torch.Tensor):
        matrices = matrices.detach().cpu().numpy()

    num_rows, num_cols = matrices.shape[:2]

    fig, axes = plt.subplots(
        num_rows,
        num_cols,
        figsize=(figsize[0] * num_cols, figsize[1] * num_rows),
        sharex=True,
        sharey=True,
        squeeze=False
    )

    for i in range(num_rows):
        for j in range(num_cols):
            im = axes[i, j].imshow(
                matrices[i, j],
                cmap=cmap,
                aspect="auto"
            )

            if titles is not None:
                axes[i, j].set_title(titles[j])

            if i == num_rows - 1:
                axes[i, j].set_xlabel(xlabel)

            if j == 0:
                axes[i, j].set_ylabel(ylabel)

    fig.colorbar(im, ax=axes, shrink=0.6)
    plt.tight_layout()
    plt.show()

