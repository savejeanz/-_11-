# -*- coding: utf-8 -*-
"""四组最终保留模型（2×2 设计）指标汇总 + Word 方法/过程/结果报告生成。

四组（2×2 设计）:
  A_基线              nnUNetv2 默认训练 (Dice+CE)
  B_Warmup09          Dice+CE+λ·soft-clDice, λ sigmoid warmup 0→0.9 (epoch 100→300)
  C_基线+后处理       A 预测 + Willis_Shape_Final 形态重建 (predictions/C)
  D_Warmup09+后处理   Warmup09 预测 + 同一形态重建管线 (predictions/D)

统一口径: 细血管指标双阈值 thin@0.8mm + thin@1.0mm，全量不剔除
（thin@0.8 下 TOPCOW_017 标签无细血管骨架、指标无定义自动置空，有效 n=64；
 thin@1.0 下 65 例全部有效。其余 63 例在两阈值下均有定义，无额外剔除。）

数据来源（已算好的逐例 CSV，本脚本只做汇总与成文，不重算指标）:
  Dice/HD95:   results/csv/sec_*.csv                (eval_secondary_metrics.py)
  thin@0.8:    results/csv/thin_{G}_{S}.csv         (eval_roi_metrics.py --thin_radius 0.8 --no_roi)
  thin@1.0:    results/csv/thin10_{G}_{S}.csv       (eval_roi_metrics.py --thin_radius 1.0 --no_roi)
               含 cldice_thin_global（细血管骨架 clDice）与 dice_thin_global（细血管区域 Dice，
               区域 R = label & (EDT_label < r)，分子分母均限定在 R 内）

输出:
  4_结果CSV/汇总对比/four_groups_final_percase.csv   逐例长表
  4_结果CSV/汇总对比/four_groups_final_summary.csv   汇总表(均值±std + Wilcoxon p vs A)
  4_结果CSV/汇总对比/四组模型_训练与评测报告.docx    Word 报告

用法: /opt/miniconda3/envs/brats_nnunet/bin/python final_four_groups_report.py
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

PKG = Path(__file__).resolve().parent.parent
CSV_IN = PKG / 'results' / 'csv'          # run_eval_all.sh 输出的逐例 CSV
CSV_OUT = PKG / 'results'                 # 汇总表输出目录（可用环境变量覆盖）
DOCX_OUT = CSV_OUT / '四组模型_训练与评测报告.docx'

SET_LIST = ['TopCoW', 'LA', 'IXI']
SETS = SET_LIST  # 兼容 bootstrap_four_groups_ci.py 引用


def _group_spec(tag):
    """thin_{G}_{S}.csv 为 0.8mm，thin10_{G}_{S}.csv 为 1.0mm。"""
    return {
        'sec':    {s: f'sec_{tag}_{s}.csv' for s in SET_LIST},
        'thin':   {s: f'thin_{tag}_{s}.csv' for s in SET_LIST},
        'thin10': {s: f'thin10_{tag}_{s}.csv' for s in SET_LIST},
    }


GROUPS = {
    'A_基线': _group_spec('A'),
    'B_Warmup09': _group_spec('B'),
    'C_基线+后处理': _group_spec('C'),
    'D_Warmup09+后处理': _group_spec('D'),
}


def read_sec(path):
    """Dice/HD95/β0 逐例: {case: (dice, hd95, beta0_err)}；hd95 为 inf 视为无效。"""
    out = {}
    for r in csv.DictReader(open(path)):
        try:
            hd = float(r['hd95_mm'])
        except (ValueError, KeyError):
            hd = np.nan
        if np.isinf(hd):
            hd = np.nan
        try:
            b0 = int(r['beta0_err'])
        except (ValueError, KeyError):
            b0 = np.nan
        out[r['case']] = (float(r['dice']), hd, b0)
    return out


def read_thin(path):
    """thin@0.8 逐例: (cldice_thin, dice_thin_region) 两个字典；空串(标签无细血管)不计。"""
    cl, dth = {}, {}
    for r in csv.DictReader(open(path)):
        v = r.get('cldice_thin_global', '')
        if v not in ('', None):
            cl[r['case']] = float(v)
        v2 = r.get('dice_thin_global', '')
        if v2 not in ('', None):
            dth[r['case']] = float(v2)
    return cl, dth


def load_all():
    data = {}  # data[group][set] = {'dice':{...},'hd95':{...},'beta0':{...},'thin':{...},'dthin':{...},'thin10':{...},'dthin10':{...}}
    for g, spec in GROUPS.items():
        data[g] = {}
        for s in SETS:
            sec = read_sec(CSV_IN / spec['sec'][s])
            thin, dthin = read_thin(CSV_IN / spec['thin'][s])
            thin10, dthin10 = read_thin(CSV_IN / spec['thin10'][s])
            data[g][s] = {
                'dice': {c: v[0] for c, v in sec.items()},
                'hd95': {c: v[1] for c, v in sec.items()},
                'beta0': {c: v[2] for c, v in sec.items()},
                'thin': thin, 'dthin': dthin,
                'thin10': thin10, 'dthin10': dthin10,
            }
    return data


def ms(vals):
    """mean±std 字符串；空列表返回 -。"""
    if not vals:
        return '-'
    a = np.asarray(list(vals), float)
    return f'{a.mean():.4f}±{a.std(ddof=1):.4f}'


def paired(group_vals, base_vals):
    """按共同 case 配对，返回 (group_arr, base_arr, wilcoxon_p)。"""
    common = sorted(set(group_vals) & set(base_vals))
    g = np.array([group_vals[c] for c in common], float)
    b = np.array([base_vals[c] for c in common], float)
    ok = ~(np.isnan(g) | np.isnan(b))
    g, b = g[ok], b[ok]
    if len(g) < 3 or np.allclose(g, b):
        return g, b, None
    try:
        return g, b, float(wilcoxon(g, b).pvalue)
    except ValueError:
        return g, b, None


def build_summary(data):
    """汇总行: group, dataset, n, 指标 mean±std, 相对 A 的 Wilcoxon p。"""
    rows, percase = [], []
    base = data['A_基线']
    for g in GROUPS:
        for s in SETS + ['总(65)']:
            sets_ = SETS if s == '总(65)' else [s]
            dic = {c: v for ss in sets_ for c, v in data[g][ss]['dice'].items()}
            hd = {c: v for ss in sets_ for c, v in data[g][ss]['hd95'].items()}
            b0 = {c: v for ss in sets_ for c, v in data[g][ss]['beta0'].items()}
            th = {c: v for ss in sets_ for c, v in data[g][ss]['thin'].items()}
            dth = {c: v for ss in sets_ for c, v in data[g][ss]['dthin'].items()}
            th10 = {c: v for ss in sets_ for c, v in data[g][ss]['thin10'].items()}
            dth10 = {c: v for ss in sets_ for c, v in data[g][ss]['dthin10'].items()}
            bdic = {c: v for ss in sets_ for c, v in base[ss]['dice'].items()}
            bhd = {c: v for ss in sets_ for c, v in base[ss]['hd95'].items()}
            bb0 = {c: v for ss in sets_ for c, v in base[ss]['beta0'].items()}
            bth = {c: v for ss in sets_ for c, v in base[ss]['thin'].items()}
            bdth = {c: v for ss in sets_ for c, v in base[ss]['dthin'].items()}
            bth10 = {c: v for ss in sets_ for c, v in base[ss]['thin10'].items()}
            bdth10 = {c: v for ss in sets_ for c, v in base[ss]['dthin10'].items()}
            _, _, p_dice = paired(dic, bdic)
            _, _, p_hd = paired(hd, bhd)
            _, _, p_b0 = paired(b0, bb0)
            _, _, p_th = paired(th, bth)
            _, _, p_dth = paired(dth, bdth)
            _, _, p_th10 = paired(th10, bth10)
            _, _, p_dth10 = paired(dth10, bdth10)
            rows.append({
                'group': g, 'dataset': s, 'n_dice_hd95': len(dic), 'n_thin08_valid': len(th),
                'n_thin10_valid': len(th10),
                'dice_mean_std': ms(dic.values()), 'hd95_mean_std': ms(hd.values()),
                'beta0_err_mean_std': ms(b0.values()),
                'cldice_thin08_mean_std': ms(th.values()),
                'dice_thin08_mean_std': ms(dth.values()),
                'cldice_thin10_mean_std': ms(th10.values()),
                'dice_thin10_mean_std': ms(dth10.values()),
                'p_wilcoxon_vs_A_dice': p_dice, 'p_wilcoxon_vs_A_hd95': p_hd,
                'p_wilcoxon_vs_A_beta0': p_b0, 'p_wilcoxon_vs_A_thin08': p_th,
                'p_wilcoxon_vs_A_dthin08': p_dth, 'p_wilcoxon_vs_A_thin10': p_th10,
                'p_wilcoxon_vs_A_dthin10': p_dth10,
            })
            for c in sorted(dic):
                percase.append({'group': g, 'dataset': s if s != '总(65)' else 'ALL', 'case': c,
                                'dice': dic[c], 'hd95_mm': hd.get(c, ''),
                                'beta0_err': b0.get(c, ''), 'cldice_thin08': th.get(c, ''),
                                'dice_thin08': dth.get(c, ''), 'cldice_thin10': th10.get(c, ''),
                                'dice_thin10': dth10.get(c, '')})
    return rows, percase


def add_p(doc, text, size=10.5, bold=False, align=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = __import__('docx').shared.Pt(size)
    r.bold = bold
    r.font.name = 'Times New Roman'
    r._element.rPr.rFonts.set(__import__('docx').oxml.ns.qn('w:eastAsia'), '宋体')
    if align:
        p.alignment = align
    return p


def make_docx(rows):
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn

    doc = Document()
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

    def h(text, lvl):
        p = doc.add_heading(text, level=lvl)
        for r in p.runs:
            r.font.name = 'Times New Roman'
            r.font.color.rgb = __import__('docx').shared.RGBColor(0, 0, 0)
            r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
        return p

    def para(text, bold=False):
        return add_p(doc, text, bold=bold)

    def table(headers, rows_, widths=None):
        t = doc.add_table(rows=1 + len(rows_), cols=len(headers))
        t.style = 'Table Grid'
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, htxt in enumerate(headers):
            cell = t.rows[0].cells[j]
            cell.text = ''
            r = cell.paragraphs[0].add_run(htxt)
            r.bold = True
            r.font.size = Pt(9)
            r.font.name = 'Times New Roman'
            r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        for i, row in enumerate(rows_):
            for j, v in enumerate(row):
                cell = t.rows[i + 1].cells[j]
                cell.text = ''
                r = cell.paragraphs[0].add_run(str(v))
                r.font.size = Pt(9)
                r.font.name = 'Times New Roman'
                r._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
        if widths:
            for j, w in enumerate(widths):
                for row in t.rows:
                    row.cells[j].width = Cm(w)
        return t

    # ---------- 标题 ----------
    ttl = doc.add_heading('Willis 环血管分割：四组模型训练与评测报告', level=0)
    for r in ttl.runs:
        r.font.name = 'Times New Roman'
        r._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
    add_p(doc, '2×2 设计：训练方法（基线 / Warmup09 软骨架损失）× 有无后处理', size=11)

    # ---------- 1 数据 ----------
    h('1 数据', 1)
    para('主数据集采用 TopCoW 2024 数据发布（MRA 模态，DOI: 10.5281/zenodo.15692630）的 125 例，'
         '按官方 roi_loc 标注框裁剪为 Willis 环 ROI（Dataset003_TopCoWROI），标签为二值血管分割'
         '（0=背景，1=血管）。按 nnU-Net fold 0 划分：100 例训练、25 例内部测试。')
    para('外部独立验证集两个：Lausanne TOF-MRA（20 例，DOI: 10.1007/s12021-022-09597-0）与 '
         'IXI（20 例，brain-development.org），均按与 TopCoW 相同的 ROI 裁剪规则处理并配对官方标注。'
         '三个测试集合计 65 例，四个组的预测均在完全相同的 65 例上产生与评价。')

    # ---------- 2 训练方法 ----------
    h('2 模型训练方法', 1)
    para('四组中两组来自不同训练方案、两组为其对应的后处理版本，构成"训练方法 × 有无后处理"的 2×2 对比。'
         '训练框架统一为 nnU-Net v2（PlainConvUNet，6 stage，32→320 特征），3d_fullres 配置两组完全一致：'
         'patch 40×128×160，batch size 4，目标 spacing (0.60, 0.297, 0.297) mm，强度不做归一化'
         '（NoNormalization），batch_dice=False，其余超参（优化器、数据增强、学习率策略、1000 epoch 上限）'
         '均为 nnU-Net 默认，保证可比性。模型选择均以训练集 EMA pseudo Dice 为判据取 checkpoint_best。')
    para('（1）A_基线：nnUNetTrainer 默认损失（Soft Dice + Cross Entropy）。训练采用 EMA pseudo Dice '
         '早停监控（patience=30），于 epoch 43 触发早停，checkpoint_best 即 epoch 43（EMA 0.9528）。')
    para('（2）B_Warmup09：自定义 trainer（nnUNetTrainerSoftClDiceWarmup09），损失为 '
         'L = L_Dice + L_CE + λ(t)·(1 − soft-clDice)。soft-clDice 采用软骨架迭代 3 次的官方实现；'
         '权重 λ(t) 采用 sigmoid 预热日程：前 100 个 epoch λ=0（先以 Dice+CE 稳定网络），'
         'epoch 100→300 按 λ(e)=0.9/(1+exp(−5(2p−1))) 平滑升至 0.9 后保持恒定。'
         'checkpoint_best 取 epoch 335（EMA 0.9592）。')
    para('（3）C_基线+后处理（P1）：对 A 组预测逐例执行 Willis_Shape_Final 形态重建管线：'
         '基于 MRA 灰度脊线（vessel ridge response）与图像种子的骨架修复，再经微断口/斜向走行修复'
         '（micro/oblique repair）与 shape grow 局部扩展；修复过程只增不删原始预测体素，'
         '不使用人工标签与组间信息。')
    para('（4）D_Warmup09+后处理：对 B 组（Warmup09）预测逐例执行与 C 组完全相同的 '
         'Willis_Shape_Final 形态重建管线（骨架修复 → micro/oblique 修复 → shape grow，'
         '只增不删，不使用人工标签与组间信息），从而在相同的后处理条件下比较两组训练方案。')
    para('推理统一使用 nnUNetv2_predict 并指定 checkpoint_best，对内部 25 例与外部 LA/IXI 各 20 例'
         '生成二值预测；后处理组在对应原始预测（A 或 B）输出上逐例执行。')

    # ---------- 3 评测方法 ----------
    h('3 评测方法与过程', 1)
    para('全部预测在原始 ROI 体素空间与配对金标准逐例比较，计算三类指标：')
    para('① Dice：二值全图 Dice 系数；', bold=False)
    para('② HD95（mm）：分别提取预测与标签表面体素（前景且 6 邻域含背景），计算双向表面距离的 95 '
         '百分位并取最大值（对称 HD95），单位 mm；')
    para('③ β0 误差：预测与标签在 26 邻域（3×3×3 完全连通）下的连通分量数之差'
         '（β0_pred − β0_gt），可正可负，越接近 0 表示拓扑结构（碎片/假阳性桥接）越接近真实；')
    para('④ thin@r mm clDice（剔除主干的细血管连通性，r=0.8 与 1.0 双阈值）：对预测与标签分别做'
         '物理毫米距离变换（EDT），骨架点上 EDT 值即血管半径；仅保留半径 < r 的骨架点'
         '（即剔除主干骨架），以细骨架与血管体素的重合度计算 tprec/tsens 后合成 clDice——'
         '分子分母均限定在细血管骨架上，避免主干体积稀释收益。0.8mm 侧重最细末梢、1.0mm 略放宽'
         '以提高统计稳定性；标签中不存在细血管骨架的例不计入统计'
         '（0.8mm 下 TopCoW 有 1 例无细骨架，全库有效 n=64；1.0mm 下 65 例全部有效）。')
    para('⑤ thin@r mm 细血管区域 Dice：区域 R 定义为标签体素中 EDT < r 者（即标签细血管区域），'
         'Dice 的分子（预测∩标签）与分母（|预测|+|标签|）均限定在 R 内计算——'
         '衡量细血管体素层面的分割精度，与 ④ 的骨架连通性互补。标签中不存在细血管区域的例不计入。')
    para('评测脚本：Dice/HD95 由 eval_secondary_metrics.py 计算，'
         'thin@0.8 与 thin@1.0 的 clDice 与细血管区域 Dice 由 eval_roi_metrics.py '
         '--thin_radius {0.8,1.0} --no_roi 计算（Dataset003 为 ROI 裁剪图故整图即 ROI），'
         '批量入口 evaluation/run_eval_all.sh。逐例结果保存于 results/csv/，'
         '汇总表由 analysis/final_four_groups_report.py 生成于 results/。'
         '组间差异采用逐例配对 Wilcoxon 符号秩检验，以 A_基线为参照。')

    # ---------- 4 结果 ----------
    h('4 结果', 1)
    para('四个组在三个测试集上的指标汇总（均值±标准差）见表 1，组间配对 Wilcoxon 检验 p 值见表 2。')

    add_p(doc, '表 1  四组模型在三个测试集上的 Dice、HD95、β0 误差与双阈值细血管指标（mean±std）',
          bold=True, size=10)
    rows_t1 = []
    for r in rows:
        rows_t1.append([r['group'], r['dataset'], r['n_dice_hd95'],
                        r['n_thin08_valid'], r['n_thin10_valid'],
                        r['dice_mean_std'], r['hd95_mean_std'], r['beta0_err_mean_std'],
                        r['cldice_thin08_mean_std'], r['cldice_thin10_mean_std'],
                        r['dice_thin08_mean_std']])
    table(['组', '数据集', 'n', 'n(0.8)', 'n(1.0)', 'Dice', 'HD95 (mm)', 'β0 误差',
           'thin@0.8 clDice', 'thin@1.0 clDice', 'thin@0.8 Dice'],
          rows_t1, widths=[2.4, 1.4, 0.8, 0.9, 0.9, 2.0, 1.7, 1.7, 2.2, 2.2, 2.2])

    add_p(doc, '表 2  与 A_基线逐例配对 Wilcoxon 符号秩检验 p 值', bold=True, size=10)
    rows_t2 = []
    for r in rows:
        def fp(v):
            if v is None:
                return '-'
            return '<0.001' if v < 0.001 else f'{v:.3f}'
        rows_t2.append([r['group'], r['dataset'], fp(r['p_wilcoxon_vs_A_dice']),
                        fp(r['p_wilcoxon_vs_A_hd95']), fp(r['p_wilcoxon_vs_A_beta0']),
                        fp(r['p_wilcoxon_vs_A_thin08']), fp(r['p_wilcoxon_vs_A_thin10']),
                        fp(r['p_wilcoxon_vs_A_dthin08'])])
    table(['组', '数据集', 'p (Dice)', 'p (HD95)', 'p (β0)',
           'p (thin08 clDice)', 'p (thin10 clDice)', 'p (thin08 Dice)'],
          rows_t2, widths=[2.8, 1.6, 2.0, 2.0, 2.0, 2.4, 2.4, 2.4])

    # 动态发现
    def get(g, ds):
        return next(x for x in rows if x['group'] == g and x['dataset'] == ds)

    tot = {g: get(g, '总(65)') for g in GROUPS}

    def ds_row(g, ds):
        return next(x for x in rows if x['group'] == g and x['dataset'] == ds)

    para('主要发现：', bold=True)
    para(f"（1）训练方案（B vs A）：Warmup09 的收益集中在细血管——thin@0.8mm clDice 由 "
         f"{tot['A_基线']['cldice_thin08_mean_std']} 升至 {tot['B_Warmup09']['cldice_thin08_mean_std']}"
         f"（p={tot['B_Warmup09']['p_wilcoxon_vs_A_thin08']}），thin@0.8mm 细血管区域 Dice 由 "
         f"{tot['A_基线']['dice_thin08_mean_std']} 升至 {tot['B_Warmup09']['dice_thin08_mean_std']}"
         f"（p={tot['B_Warmup09']['p_wilcoxon_vs_A_dthin08']}）；β0 连通分量误差组间无显著差异"
         f"（A {tot['A_基线']['beta0_err_mean_std']} vs B {tot['B_Warmup09']['beta0_err_mean_std']}，"
         f"p={tot['B_Warmup09']['p_wilcoxon_vs_A_beta0']}）；全局 Dice/HD95 基本持平"
         f"（Dice {tot['A_基线']['dice_mean_std']} → {tot['B_Warmup09']['dice_mean_std']}）。"
         f"thin@1.0mm clDice 的组间差异较小"
         f"（A {tot['A_基线']['cldice_thin10_mean_std']} vs B {tot['B_Warmup09']['cldice_thin10_mean_std']}），"
         f"与 1.0mm 阈值下细骨架统计天花板效应一致，细血管差异主要在 0.8mm 阈值与体积指标上体现。")
    para(f"（2）后处理（基线路线，C vs A）：形态重建对外部集几乎零改动（体素级验证：LA 仅少量例改动、"
         f"IXI 无改动），总体 thin@0.8mm clDice "
         f"{tot['A_基线']['cldice_thin08_mean_std']} → {tot['C_基线+后处理']['cldice_thin08_mean_std']}，"
         f"thin@1.0mm 基本持平（{tot['A_基线']['cldice_thin10_mean_std']} → "
         f"{tot['C_基线+后处理']['cldice_thin10_mean_std']}），Dice/HD95/β0 变化均在噪声范围内。")
    para(f"（3）后处理（Warmup09 路线，D vs B）：总体上后处理未带来细血管连通性进一步增益——"
         f"thin@0.8mm clDice {tot['B_Warmup09']['cldice_thin08_mean_std']} → "
         f"{tot['D_Warmup09+后处理']['cldice_thin08_mean_std']}，thin@1.0mm "
         f"{tot['B_Warmup09']['cldice_thin10_mean_std']} → {tot['D_Warmup09+后处理']['cldice_thin10_mean_std']}。"
         f"仅内部 TopCoW 的 thin@0.8mm 有小幅提升"
         f"（{ds_row('B_Warmup09','TopCoW')['cldice_thin08_mean_std']} → "
         f"{ds_row('D_Warmup09+后处理','TopCoW')['cldice_thin08_mean_std']}），"
         f"外部集 LA/IXI 的细血管指标持平或略降，反映现有后处理管线的断口判定与修复阈值"
         f"均在 TopCoW 内部集标定，跨集外推几乎无触发甚至引入轻微副作用。")
    para('（4）总体结论：Warmup09 训练方案是细血管分割质量的主要有效因素；'
         '在本数据配置下 Willis_Shape_Final 形态重建后处理对外部集几乎零改动，'
         '不能带来可靠的额外细血管连通性增益。'
         '注：早期版本曾报告 D 组 thin@0.8mm=0.8157 的大幅后处理增益，经批次溯源确认系 '
         'LA/IXI 后处理输入被误用为另一模型（SoftClDice_03）的预测批次所致（混批次假象），'
         '本表为全批次同源（Warmup09 批次）修正后的最终口径。'
         '最终推荐模型为 B_Warmup09（不加后处理）。')

    # ---------- 5 文件清单 ----------
    h('5 结果文件与复现', 1)
    for line in [
        '逐例指标：results/csv/sec_{A,B,C,D}_{TopCoW,LA,IXI}.csv（Dice/HD95/β0），'
        'thin_{A,B,C,D}_{TopCoW,LA,IXI}.csv（thin@0.8），thin10_{A,B,C,D}_{TopCoW,LA,IXI}.csv（thin@1.0）',
        '汇总表：results/four_groups_final_summary.csv；逐例长表 results/four_groups_final_percase.csv；'
        'Bootstrap 95% CI：results/bootstrap_four_groups_ci.csv',
        '评测脚本：evaluation/eval_secondary_metrics.py、evaluation/eval_roi_metrics.py、'
        'evaluation/run_eval_all.sh',
        '汇总报告生成脚本：analysis/final_four_groups_report.py、analysis/bootstrap_four_groups_ci.py',
        '预测目录：predictions/{A,B}/{TopCoW,LA,IXI}（nnUNetv2 推理），'
        'predictions/{C,D}/{TopCoW,LA,IXI}（=A/B 预测经 Willis_Shape_Final 形态重建，'
        '由 run_repro.sh 的 postproc 步骤经 postprocessing/postproc_shape_w09.py 生成）',
        '一键复现：bash run_repro.sh all（推理 → 后处理 → 评测），再运行本脚本生成汇总表',
    ]:
        para('• ' + line)

    doc.save(DOCX_OUT)
    print(f'报告已生成: {DOCX_OUT}')


def main():
    CSV_OUT.mkdir(parents=True, exist_ok=True)
    data = load_all()
    rows, percase = build_summary(data)
    with open(CSV_OUT / 'four_groups_final_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(CSV_OUT / 'four_groups_final_percase.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(percase[0].keys()))
        w.writeheader()
        w.writerows(percase)
    print(f'汇总表: {CSV_OUT}/four_groups_final_summary.csv')
    for r in rows:
        print(r)
    make_docx(rows)


if __name__ == '__main__':
    main()
