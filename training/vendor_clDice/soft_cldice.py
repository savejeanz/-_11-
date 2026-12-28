# -*- coding: utf-8 -*-
"""soft-clDice 拓扑损失，官方 clDice 实现。

来源: https://github.com/jocpae/clDice (clDice-torch/CLDice.py, MIT License)
论文: Shit et al., "clDice - a Novel Topology-Preserving Loss Function for Tubular
      Structure Segmentation", CVPR 2021 (arXiv:2003.07311)
输入为前景概率图 (B,1/D,H,W)，值域 [0,1]；返回 1 - clDice（越小越好）。
"""
import torch

try:
    from .soft_skeleton import soft_skel
except ImportError:  # 与 Trainer 同目录平铺安装时
    from soft_skeleton import soft_skel


def soft_dice(y_pred, y_true):
    """Dice for tensor with shape (B,1,D,H,W)"""
    return (
        2.0 * (y_true * y_pred).sum() / (y_true + y_pred).sum()
        if (y_true + y_pred).sum() > 0 else 0.0
    )


def soft_cldice(pred, target, iter_=3, smooth=1.0):
    """soft-clDice 损失。
    :param pred:    前景概率图 (B,1,D,H,W)，值域 [0,1]（注意不是 logits）
    :param target:  前景二值掩膜 (B,1,D,H,W)
    :param iter_:   软骨架迭代次数，需大于血管半径对应的体素数
    """
    skel_pred = soft_skel(pred, iter_)
    skel_target = soft_skel(target, iter_)
    # Tprec: 预测骨架落在真实血管内的比例（惩罚假阳性/多余分支）
    tprec = (torch.sum(skel_pred * target) + smooth) / (torch.sum(skel_pred) + smooth)
    # Tsens: 真实骨架被预测覆盖的比例（惩罚断裂/漏检）
    tsens = (torch.sum(skel_target * pred) + smooth) / (torch.sum(skel_target) + smooth)
    cldice = 2.0 * (tprec * tsens) / (tprec + tsens)
    return 1.0 - cldice


def soft_cldice_torch(pred, target, iter_=3, smooth=1.0):
    """兼容别名，与官方 CLDice.py 中 soft_cldice 等价。"""
    return soft_cldice(pred, target, iter_, smooth)
