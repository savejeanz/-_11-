# -*- coding: utf-8 -*-
"""nnU-Net v2 自定义 Trainer：Dice + CE + λ·soft-clDice 联合拓扑损失。

对应方案: L_total = L_Dice + L_CE + λ·(1 - clDice)
soft-clDice 官方实现见 code/vendor/clDice/（jocpae/clDice, MIT），
Trainer 封装模式参考 nnUNetTrainerTopkLoss.py（_build_loss + DeepSupervisionWrapper）。

安装（nnUNet 通过递归搜索 nnunetv2.training.nnUNetTrainer 包发现自定义 Trainer）:
  cp nnUNetTrainerSoftClDice.py /path/to/venv/lib/python3.12/site-packages/nnunetv2/training/nnUNetTrainer/variants/loss/

用法:
  nnUNetv2_train 001 3d_fullres 0 -tr nnUNetTrainerSoftClDice_03
可用 Trainer:
  nnUNetTrainerSoftClDice      λ=0.5（基准）
  nnUNetTrainerSoftClDice_01   λ=0.1
  nnUNetTrainerSoftClDice_03   λ=0.3
  nnUNetTrainerSoftClDice_05   λ=0.5
  nnUNetTrainerSoftClDiceWarmup09  λ sigmoid warm-up 0→0.9（100 epoch 前 0，100→300 升满）
其余超参（epoch 数、优化器、增强、patch size）均沿用 nnUNetTrainer 默认，保证与 A 组基线可比。
"""
import numpy as np
import torch
from torch import nn
from torch.nn.functional import softmax

from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import softmax_helper_dim1


class DC_and_CE_and_SoftClDice_loss(nn.Module):
    """L = weight_ce·CE + weight_dice·Dice + weight_cldice·(1 - soft-clDice)

    net_output 为网络 logits (B,C,...)；target 为 (B,1,...) long 型标签（含深监督下采样版本）。
    """

    def __init__(self, soft_dice_kwargs, ce_kwargs, cldice_iter=3,
                 weight_ce=1, weight_dice=1, weight_cldice=1, ignore_label=None,
                 dice_class=MemoryEfficientSoftDiceLoss):
        super().__init__()
        if ignore_label is not None:
            ce_kwargs['ignore_index'] = ignore_label
        self.dc_ce = DC_and_CE_loss(soft_dice_kwargs, ce_kwargs,
                                    weight_ce=weight_ce, weight_dice=weight_dice,
                                    ignore_label=ignore_label, dice_class=dice_class)
        self.weight_cldice = weight_cldice
        self.cldice_iter = cldice_iter
        self.ignore_label = ignore_label

    def forward(self, net_output: torch.Tensor, target: torch.Tensor):
        dc_ce = self.dc_ce(net_output, target)
        if self.weight_cldice == 0:
            return dc_ce

        # 前景概率（通道 1 = vessel）；骨架化要求概率图，非 logits
        probs_fg = softmax(net_output, dim=1)[:, 1:2]
        fg_target = (target[:, 0:1] == 1).float()
        if self.ignore_label is not None:
            # ignore 区域不参与拓扑项
            fg_target = fg_target * (target[:, 0:1] != self.ignore_label).float()

        try:  # 与本文件同目录安装进 nnunetv2 时（README 3 文件平铺）
            from .soft_cldice import soft_cldice
        except ImportError:
            try:  # 以 code/vendor 为包路径时
                from vendor.clDice.soft_cldice import soft_cldice
            except ImportError:
                from soft_cldice import soft_cldice
        cl_loss = soft_cldice(probs_fg, fg_target, iter_=self.cldice_iter)
        return dc_ce + self.weight_cldice * cl_loss


class nnUNetTrainerSoftClDice(nnUNetTrainer):
    """λ=0.5 基准。"""
    cldice_lambda = 0.5
    cldice_iter = 3  # 软骨架迭代次数；Willis 环细血管 3 次即可，必要时在验证集上调

    def _build_loss(self):
        assert not self.label_manager.has_regions, 'regions not supported by this trainer'
        loss = DC_and_CE_and_SoftClDice_loss(
            {'batch_dice': self.configuration_manager.batch_dice,
             'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp},
            {},
            cldice_iter=self.cldice_iter,
            weight_ce=1, weight_dice=1, weight_cldice=self.cldice_lambda,
            ignore_label=self.label_manager.ignore_label if self.label_manager.has_ignore_label else None,
            dice_class=MemoryEfficientSoftDiceLoss,
        )

        deep_supervision_scales = self._get_deep_supervision_scales()
        # 分辨率越低权重越低（与 nnUNet 默认一致），最低两个输出不参与
        weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
        weights[-1] = 0
        weights = weights / weights.sum()
        return DeepSupervisionWrapper(loss, weights)


class nnUNetTrainerSoftClDice_01(nnUNetTrainerSoftClDice):
    cldice_lambda = 0.1


class nnUNetTrainerSoftClDice_03(nnUNetTrainerSoftClDice):
    cldice_lambda = 0.3


class nnUNetTrainerSoftClDice_05(nnUNetTrainerSoftClDice):
    cldice_lambda = 0.5


class nnUNetTrainerSoftClDiceWarmup09(nnUNetTrainerSoftClDice):
    """λ sigmoid warm-up：前 warmup_start epoch 为 0（Dice+CE 先稳定），
    warmup_start→warmup_end 之间按 Mean Teacher 式 sigmoid 曲线升到 cldice_lambda，
    之后保持不变。曲线公式: λ(e)=λ_max/(1+exp(-5·(2p-1)))，p=(e-start)/(end-start)。
    """

    cldice_lambda = 0.9
    warmup_start_epoch = 100
    warmup_end_epoch = 300

    def _build_loss(self):
        loss = super()._build_loss()
        # DeepSupervisionWrapper 内部 self.loss 是所有深监督尺度共享的复合 loss 实例
        self._cldice_loss_module = loss.loss
        return loss

    def _current_cldice_lambda(self):
        e = self.current_epoch
        s, t = self.warmup_start_epoch, self.warmup_end_epoch
        if e <= s:
            return 0.0
        p = (e - s) / (t - s)
        if p >= 1:
            return self.cldice_lambda
        return self.cldice_lambda / (1 + np.exp(-5 * (2 * p - 1)))

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        lam = self._current_cldice_lambda()
        # 复合 loss 对所有深监督尺度共享同一实例，直接改 weight_cldice
        self._cldice_loss_module.weight_cldice = lam
        self.print_to_log_file(f'cldice warmup λ={lam:.4f} (epoch {self.current_epoch})')
