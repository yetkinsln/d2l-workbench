# -*- coding: utf-8 -*-
"""
Created on Tue Dec 23 13:51:47 2025
@author: Yetkin
"""

import torch
import importlib
import matplotlib.pyplot as plt
import os

# ============================================================
# DEVICE
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ============================================================
# DATA
# ============================================================
data_dir = "../dataset/"
file_dir = os.path.join(data_dir, "example.jpg")
img = plt.imread(file_dir)

# ============================================================
# IMPORT FUNCTIONS
# ============================================================
module = importlib.import_module('21_Obj-Detection-Boundary-Box')
box_corner_to_center = getattr(module, 'box_corner_to_center')
box_center_to_corner = getattr(module, 'box_center_to_corner')

module2 = importlib.import_module('22_Obj-Detection-Anchor-Box')
show_bboxes = getattr(module2, 'show_bboxes')
multibox_prior = getattr(module2, 'multibox_prior')

# ============================================================
# IOU
# ============================================================
def box_iou(boxes1, boxes2):
    box_area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)

    inter_ul = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    inter_lr = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    inter = (inter_lr - inter_ul).clamp(min=0)

    inter_area = inter[:, :, 0] * inter[:, :, 1]
    union = areas1[:, None] + areas2 - inter_area
    return inter_area / union

# ============================================================
# OFFSET
# ============================================================
def offset_boxes(anchors, assigned_bb, eps=1e-6):
    c_anc = box_corner_to_center(anchors)
    c_gt = box_corner_to_center(assigned_bb)

    offset_xy = 10 * (c_gt[:, :2] - c_anc[:, :2]) / c_anc[:, 2:]
    offset_wh = 5 * torch.log(eps + c_gt[:, 2:] / c_anc[:, 2:])
    return torch.cat([offset_xy, offset_wh], dim=1)

# ============================================================
# MULTIBOX TARGET
# ============================================================
def multibox_target(anchors, labels):
    device = anchors.device
    batch_size, num_anchors = labels.shape[0], anchors.shape[1]
    anchors = anchors.squeeze(0)

    bbox_offset, bbox_mask, class_labels = [], [], []

    for i in range(batch_size):
        gt = labels[i]
        gt = gt[gt[:, 0] >= 0]

        cls = torch.zeros(num_anchors, dtype=torch.long, device=device)
        mask = torch.zeros((num_anchors, 4), device=device)
        offset = torch.zeros((num_anchors, 4), device=device)

        if gt.numel() == 0:
            bbox_offset.append(offset.reshape(-1))
            bbox_mask.append(mask.reshape(-1))
            class_labels.append(cls)
            continue

        iou = box_iou(anchors, gt[:, 1:])
        max_iou, idx = iou.max(dim=1)
        pos = max_iou >= 0.5

        assigned_gt = gt[idx]
        cls[pos] = assigned_gt[pos, 0].long()
        mask[pos] = 1
        offset[pos] = offset_boxes(anchors[pos], assigned_gt[pos, 1:])

        bbox_offset.append(offset.reshape(-1))
        bbox_mask.append(mask.reshape(-1))
        class_labels.append(cls)

    return (
        torch.stack(bbox_offset),
        torch.stack(bbox_mask),
        torch.stack(class_labels)
    )

# ============================================================
# DATA (CUDA)
# ============================================================
ground_truth = torch.tensor([
    [0, 0.1, 0.08, 0.52, 0.92],
    [1, 0.55, 0.2, 0.9, 0.88]
], device=device)

anchors = torch.tensor([
    [0, 0.1, 0.2, 0.3],
    [0.15, 0.2, 0.4, 0.4],
    [0.63, 0.05, 0.88, 0.98],
    [0.66, 0.45, 0.8, 0.8],
    [0.57, 0.3, 0.92, 0.9]
], device=device)

h, w = img.shape[:2]
X = torch.rand((1, 3, h, w), device=device)

Y = multibox_prior(X, sizes=[0.75, 0.5, 0.25], ratios=[1, 2, 0.5])
boxes = Y.reshape(h, w, 5, 4)

bbox_scale = torch.tensor((w, h, w, h), device=device)

# ============================================================
# VISUALIZATION (CPU)
# ============================================================
fig = plt.imshow(img)
show_bboxes(fig.axes,
            (ground_truth[:, 1:] * bbox_scale).cpu(),
            ['parr1', 'parr2'],
            'k')
show_bboxes(fig.axes,
            (anchors * bbox_scale).cpu(),
            ['0', '1', '2', '3', '4'])

# ============================================================
# TARGET
# ============================================================
labels = multibox_target(
    anchors.unsqueeze(0),
    ground_truth.unsqueeze(0)
)

# ============================================================
# INVERSE OFFSET
# ============================================================
def offset_inverse(anchors, offset_preds):
    anc = box_corner_to_center(anchors)
    pred_xy = offset_preds[:, :2] * anc[:, 2:] / 10 + anc[:, :2]
    pred_wh = torch.exp(offset_preds[:, 2:] / 5) * anc[:, 2:]
    return box_center_to_corner(torch.cat([pred_xy, pred_wh], dim=1))

# ============================================================
# NMS
# ============================================================
def nms(boxes, scores, iou_threshold):
    order = torch.argsort(scores, descending=True)
    keep = []

    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        iou = box_iou(
            boxes[i].unsqueeze(0),
            boxes[order[1:]]
        ).squeeze()
        order = order[1:][iou <= iou_threshold]

    return torch.tensor(keep, device=boxes.device)

# ============================================================
# MULTIBOX DETECTION
# ============================================================
def multibox_detection(cls_probs, offset_preds, anchors,
                       nms_threshold=0.5, pos_threshold=0.01):

    batch_size = cls_probs.shape[0]
    anchors = anchors.squeeze(0)
    output = []

    for b in range(batch_size):
        cls_prob = cls_probs[b]
        offset = offset_preds[b].reshape(-1, 4)

        conf, class_id = torch.max(cls_prob[1:], dim=0)
        class_id += 1

        predicted_boxes = offset_inverse(anchors, offset)
        keep = nms(predicted_boxes, conf, nms_threshold)

        result = torch.zeros((anchors.shape[0], 6), device=cls_probs.device)
        result[:, 0] = -1

        for i in keep:
            if conf[i] < pos_threshold:
                continue
            result[i, 0] = class_id[i]
            result[i, 1] = conf[i]
            result[i, 2:] = predicted_boxes[i]

        output.append(result)

    return torch.stack(output)

# ============================================================
# FINAL TEST
# ============================================================
anchors2 = torch.tensor([
    [0.1, 0.08, 0.52, 0.92],
    [0.08, 0.2, 0.56, 0.95],
    [0.15, 0.3, 0.62, 0.91],
    [0.55, 0.2, 0.9, 0.88]
], device=device)

offset_preds = torch.zeros(anchors2.numel(), device=device)

cls_probs = torch.tensor([
    [0, 0, 0, 0],
    [0.9, 0.8, 0.7, 0.1],
    [0.1, 0.2, 0.3, 0.9]
], device=device)

output = multibox_detection(
    cls_probs.unsqueeze(0),
    offset_preds.unsqueeze(0),
    anchors2.unsqueeze(0)
)

fig = plt.imshow(img)
for i in output[0].cpu().numpy():
    if i[0] == -1:
        continue
    label = f'class={int(i[0])}, conf={i[1]:.2f}'
    show_bboxes(fig.axes,
                [torch.tensor(i[2:]) * bbox_scale.cpu()],
                label)
