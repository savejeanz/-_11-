# -*- coding: utf-8 -*-
"""Soft-skeletonization（可微软骨架化），官方 clDice 实现。

来源: https://github.com/jocpae/clDice (clDice-torch/soft_skeleton.py, MIT License)
论文: Shit et al., "clDice - a Novel Topology-Preserving Loss Function for Tubular
      Structure Segmentation", CVPR 2021 (arXiv:2003.07311)
仅用标准池化算子实现腐蚀/膨胀，完全可微，可直接嵌入训练。
"""
import torch
import torch.nn.functional as F


def soft_erode(img):
    """可软腐蚀：沿各轴用 -maxpool(-x) 取 min 再逐元素取最小。支持 2D (B,C,H,W) / 3D (B,C,D,H,W)。"""
    if len(img.shape) == 4:
        p1 = -F.max_pool2d(-img, (3, 1), 1, (1, 0))
        p2 = -F.max_pool2d(-img, (1, 3), 1, (0, 1))
        return torch.min(p1, p2)
    elif len(img.shape) == 5:
        p1 = -F.max_pool3d(-img, (3, 1, 1), 1, (1, 0, 0))
        p2 = -F.max_pool3d(-img, (1, 3, 1), 1, (0, 1, 0))
        p3 = -F.max_pool3d(-img, (1, 1, 3), 1, (0, 0, 1))
        return torch.min(torch.min(p1, p2), p3)
    else:
        raise ValueError('soft_erode only supports 2D or 3D tensors')


def soft_dilate(img):
    """可软膨胀：3x3(3D 时 3x3x3) maxpool。"""
    if len(img.shape) == 4:
        return F.max_pool2d(img, (3, 3), 1, (1, 1))
    elif len(img.shape) == 5:
        return F.max_pool3d(img, (3, 3, 3), 1, (1, 1, 1))
    else:
        raise ValueError('soft_dilate only supports 2D or 3D tensors')


def soft_open(img):
    """可软开运算 = 膨胀(腐蚀)。"""
    return soft_dilate(soft_erode(img))


def soft_skel(img, iter_=3):
    """迭代提取软骨架：骨架 = Σ ReLU(腐蚀 - 开运算)，带幂等修正项。"""
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iter_):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel
