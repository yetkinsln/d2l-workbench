# -*- coding: utf-8 -*-
"""
TinySSD – Banana Detection (Clean & Correct Version)
@author: Yetkin
"""

import torch
import torchvision
from torch import nn
from torch.nn import functional as F
import matplotlib.pyplot as plt
import importlib

# -------------------------------------------------
# Utilities (D2L-style)
# -------------------------------------------------
from library.Timer import Timer
from library.Animator import Animator
from library.metrics import Accumulator

# -------------------------------------------------
# External D2L-style modules
# (Dosya isimlerinde "-" OLMAMALI)
# -------------------------------------------------
anchor_mod = importlib.import_module('22_Obj-Detection-Anchor-Box')
multibox_prior = anchor_mod.multibox_prior
show_bboxes = anchor_mod.show_bboxes

anchor_mod2 = importlib.import_module('23_Obj-Detection-Anchor-Box-2')
multibox_target = anchor_mod2.multibox_target
multibox_detection = anchor_mod2.multibox_detection

banana_mod = importlib.import_module('Banana-Detection')
load_data_bananas = banana_mod.load_data_bananas

# -------------------------------------------------
# Prediction heads
# -------------------------------------------------
def cls_predictor(in_channels, num_anchors, num_classes):
    return nn.Conv2d(
        in_channels,
        num_anchors * (num_classes + 1),
        kernel_size=3,
        padding=1
    )

def bbox_predictor(in_channels, num_anchors):
    return nn.Conv2d(
        in_channels,
        num_anchors * 4,
        kernel_size=3,
        padding=1
    )

# -------------------------------------------------
# Prediction formatting
# -------------------------------------------------
def flatten_pred(pred):
    return torch.flatten(pred.permute(0, 2, 3, 1), start_dim=1)

def concat_preds(preds):
    return torch.cat([flatten_pred(p) for p in preds], dim=1)

# -------------------------------------------------
# Backbone blocks
# -------------------------------------------------
def down_sample_blk(in_ch, out_ch):
    layers = []
    for _ in range(2):
        layers += [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        ]
        in_ch = out_ch
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)

def base_net():
    channels = [3, 16, 32, 64]
    return nn.Sequential(
        *[down_sample_blk(channels[i], channels[i+1]) for i in range(len(channels)-1)]
    )

def get_blk(i):
    if i == 0:
        return base_net()
    elif i == 1:
        return down_sample_blk(64, 128)
    elif i == 4:
        return nn.AdaptiveMaxPool2d((1, 1))
    else:
        return down_sample_blk(128, 128)

# -------------------------------------------------
# Forward helper
# -------------------------------------------------
def blk_forward(X, blk, sizes, ratios, cls_pred, bbox_pred):
    Y = blk(X)
    anchors = multibox_prior(Y, sizes=sizes, ratios=ratios)
    cls_preds = cls_pred(Y)
    bbox_preds = bbox_pred(Y)
    return Y, anchors, cls_preds, bbox_preds

# -------------------------------------------------
# Anchor configuration
# -------------------------------------------------
sizes = [
    [0.2, 0.272],
    [0.37, 0.447],
    [0.54, 0.619],
    [0.71, 0.79],
    [0.88, 0.961]
]
ratios = [[1, 2, 0.5]] * 5
num_anchors = len(sizes[0]) + len(ratios[0]) - 1

# -------------------------------------------------
# TinySSD model
# -------------------------------------------------
class TinySSD(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        channels = [64, 128, 128, 128, 128]

        for i in range(5):
            setattr(self, f'blk_{i}', get_blk(i))
            setattr(self, f'cls_{i}', cls_predictor(channels[i], num_anchors, num_classes))
            setattr(self, f'bbox_{i}', bbox_predictor(channels[i], num_anchors))

    def forward(self, X):
        anchors, cls_preds, bbox_preds = [], [], []

        for i in range(5):
            X, A, C, B = blk_forward(
                X,
                getattr(self, f'blk_{i}'),
                sizes[i],
                ratios[i],
                getattr(self, f'cls_{i}'),
                getattr(self, f'bbox_{i}')
            )
            anchors.append(A)
            cls_preds.append(C)
            bbox_preds.append(B)

        anchors = torch.cat(anchors, dim=1)
        cls_preds = concat_preds(cls_preds).reshape(
            cls_preds[0].shape[0], -1, self.num_classes + 1
        )
        bbox_preds = concat_preds(bbox_preds)

        return anchors, cls_preds, bbox_preds

# -------------------------------------------------
# Training setup
# -------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net = TinySSD(num_classes=1).to(device)

batch_size = 32
train_iter, _ = load_data_bananas(batch_size)

trainer = torch.optim.SGD(net.parameters(), lr=0.2, weight_decay=5e-4)
cls_loss = nn.CrossEntropyLoss(reduction='none')
bbox_loss = nn.L1Loss(reduction='none')

# -------------------------------------------------
# Loss & evaluation
# -------------------------------------------------
def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    batch_size, num_classes = cls_preds.shape[0], cls_preds.shape[2]

    cls = cls_loss(
        cls_preds.reshape(-1, num_classes),
        cls_labels.reshape(-1)
    ).reshape(batch_size, -1).mean(dim=1)

    bbox = bbox_loss(
        bbox_preds * bbox_masks,
        bbox_labels * bbox_masks
    ).mean(dim=1)

    return cls + bbox

def cls_eval(cls_preds, cls_labels):
    return float((cls_preds.argmax(dim=-1) == cls_labels).sum())

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    return float(torch.abs((bbox_preds - bbox_labels) * bbox_masks).sum())

# -------------------------------------------------
# Training loop
# -------------------------------------------------
num_epochs = 20
timer = Timer()
animator = Animator(
    xlabel='epoch',
    xlim=[1, num_epochs],
    legend=['class error', 'bbox mae']
)

for epoch in range(num_epochs):
    metric = Accumulator(4)
    net.train()

    for X, Y in train_iter:
        timer.start()
        trainer.zero_grad()

        X, Y = X.to(device), Y.to(device)
        anchors, cls_preds, bbox_preds = net(X)

        bbox_labels, bbox_masks, cls_labels = multibox_target(anchors, Y)
        loss = calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks)

        loss.mean().backward()
        trainer.step()

        metric.add(
            cls_eval(cls_preds, cls_labels),
            cls_labels.numel(),
            bbox_eval(bbox_preds, bbox_labels, bbox_masks),
            bbox_labels.numel()
        )

    cls_err = 1 - metric[0] / metric[1]
    bbox_mae = metric[2] / metric[3]

    animator.add(epoch + 1, (cls_err, bbox_mae))
    print(f'epoch {epoch+1}: class err {cls_err:.3f}, bbox mae {bbox_mae:.3f}')
    print(f'{len(train_iter.dataset)/timer.stop():.1f} examples/sec')

# -------------------------------------------------
# Inference & visualization
# -------------------------------------------------
def predict(X):
    net.eval()
    anchors, cls_preds, bbox_preds = net(X.to(device))
    cls_probs = F.softmax(cls_preds, dim=2).permute(0, 2, 1)
    output = multibox_detection(cls_probs, bbox_preds, anchors)
    idx = [i for i, row in enumerate(output[0]) if row[0] != -1]
    return output[0, idx]

X = torchvision.io.read_image(
    'C:/Users/Yetkin/Desktop/CE/Machine Learning/course/data/banana-detection/bananas_val/images/1.png'
).unsqueeze(0).float()

img = X.squeeze(0).permute(1, 2, 0).long()
output = predict(X)

def display(img, output, threshold=0.9):
    fig = plt.imshow(img)
    for row in output:
        score = float(row[1])
        if score < threshold:
            continue
        h, w = img.shape[:2]
        bbox = [row[2:6] * torch.tensor((w, h, w, h))]
        show_bboxes(fig.axes, bbox, f'{score:.2f}', 'w')
    plt.show()

display(img, output.cpu())
