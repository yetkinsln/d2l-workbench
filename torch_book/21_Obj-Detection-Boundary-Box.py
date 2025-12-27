# -*- coding: utf-8 -*-
"""
Created on Mon Dec 22 18:12:12 2025

@author: Yetkin
"""

import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

data_dir = "../dataset/"

file_dir = os.path.join(data_dir, "example.jpg")

img = plt.imread(file_dir)
#plt.imshow(img)

def box_corner_to_center(boxes):
    """(sol üst, sağ alt) konumundan (merkez, genişlik, yükseklik) konumuna dönüştür."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2- x1
    h = y2- y1
    boxes = torch.stack((cx, cy, w, h), axis=-1)
    return boxes


def box_center_to_corner(boxes):
    """(sol üst, sağ alt) konumundan (merkez, genişlik, yükseklik) konumuna dönüştür."""
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx- 0.5 * w
    y1 = cy- 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    boxes = torch.stack((x1, y1, x2, y2), axis=-1)
    return boxes


def bbox_to_rect(bbox, color):
    """
    Bounding box'u matplotlib Rectangle nesnesine dönüştürür.

    bbox formatı:
    (x_min, y_min, x_max, y_max)
    """
    x_min, y_min, x_max, y_max = bbox
    width = x_max - x_min
    height = y_max - y_min

    return patches.Rectangle(
        (x_min, y_min),
        width,
        height,
        fill=False,
        edgecolor=color,
        linewidth=2
    )

parr1, parr2 = [300.0, 210.0, 810.0, 1000.0], [999.0, 150.0, 1430.0, 974.0]

fig, ax = plt.subplots()
ax.imshow(img)

ax.add_patch(bbox_to_rect(parr1, 'blue'))
ax.add_patch(bbox_to_rect(parr2, 'red'))

ax.axis("off")
plt.show()
