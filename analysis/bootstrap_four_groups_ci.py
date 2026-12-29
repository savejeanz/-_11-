# -*- coding: utf-8 -*-
"""最终报告四组（A_基线 / B_Warmup09 / C_基线+后处理 / D_Warmup09+后处理）Bootstrap 95% CI 成对差异评测。

方法：成对差值 diff = 对比组 - 参照组，有放回重采样 diff 均值 10000 次，
取 2.5%/97.5% 分位数为 95% CI，同时给出配对 Wilcoxon 符号秩检验 p 值。
数据口径与评测 CSV（results/csv/sec_*.csv、thin_*.csv、thin10_*.csv）一致。

指标（与最终报告一致）：dice、hd95_mm、beta0_err、cldice_thin08、cldice_thin10、dice_thin08。
数据集：TopCoW(25)、LA(20)、IXI(20)、总(65)。
对比：主对比 B/C/D 各减 A_基线；2×2 补充对比 C-B、D-B、D-C。

输出：
  results/bootstrap_four_groups_ci.csv     每组每数据集每指标的成对差值 95% CI 汇总
  results/bootstrap_four_groups_cases.csv  逐例四组相对 A_基线的指标差值明细

用法：python analysis/bootstrap_four_groups_ci.py
"""
from itertools import combinations
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

PKG = Path(__file__).resolve().parent.parent
CSV_IN = PKG / 'results' / 'csv'
OUT_DIR = PKG / 'results'

SET_LIST = ['TopCoW', 'LA', 'IXI']


def _group_spec(tag):
    return {
        'sec':    {s: f'sec_{tag}_{s}.csv' for s in SET_LIST},
        'thin':   {s: f'thin_{tag}_{s}.csv' for s in SET_LIST},
        'thin10': {s: f'thin10_{tag}_{s}.csv' for s in SET_LIST},
    }


GROUPS_SPEC = {
    'A_基线': _group_spec('A'),
    'B_Warmup09': _group_spec('B'),
    'C_基线+后处理': _group_spec('C'),
    'D_Warmup09+后处理': _group_spec('D'),
}


def read_sec(path):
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
    data = {}
    for g, spec in GROUPS_SPEC.items():
        data[g] = {}
        for s in SET_LIST:
            sec = read_sec(CSV_IN / spec['sec'][s])
            thin, dthin = read_thin(CSV_IN / spec['thin'][s])
            thin10, dthin10 = read_thin(CSV_IN / spec['thin10'][s])
            data[g][s] = {
                'dice': {c: v[0] for c, v in sec.items()},
                'hd95': {c: v[1] for c, v in sec.items()},
                'beta0': {c: v[2] for c, v in sec.items()},
                'thin': thin,
                'dthin': dthin,
                'thin10': thin10,
                'dthin10': dthin10,
            }
    return data

N_BOOT = 10000
SEED = 20261126
METRICS = (
    ('dice', 'dice'),
    ('hd95_mm', 'hd95'),
    ('beta0_err', 'beta0'),
    ('cldice_thin08', 'thin'),
    ('cldice_thin10', 'thin10'),
    ('dice_thin08', 'dthin'),
)
SETS = SET_LIST + ['总(65)']
GROUPS = list(GROUPS_SPEC)
REF = 'A_基线'
CONTRASTS = [(g, REF) for g in GROUPS if g != REF] + [
    (g1, g0) for g0, g1 in combinations(GROUPS, 2) if g0 != REF
]


def pooled(data, g, s, key):
    sets_ = SET_LIST if s == '总(65)' else [s]
    return {c: v for ss in sets_ for c, v in data[g][ss][key].items()}


def bootstrap_ci(diff, rng):
    n = len(diff)
    boots = np.empty(N_BOOT)
    for i in range(N_BOOT):
        boots[i] = diff[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(boots, (2.5, 97.5))
    return float(lo), float(hi)


def main():
    rng = np.random.default_rng(SEED)
    data = load_all()
    summary, details = [], []

    for g, ref in CONTRASTS:
        kind = '主对比(相对A_基线)' if ref == REF else '2x2补充对比'
        for s in SETS:
            for label, key in METRICS:
                vg = pooled(data, g, s, key)
                vr = pooled(data, ref, s, key)
                cases = sorted(set(vg) & set(vr))
                vals_g = np.array([vg[c] for c in cases], float)
                vals_r = np.array([vr[c] for c in cases], float)
                ok = ~(np.isnan(vals_g) | np.isnan(vals_r))
                cases = [c for c, k in zip(cases, ok) if k]
                vals_g, vals_r = vals_g[ok], vals_r[ok]
                diff = vals_g - vals_r
                n = len(diff)
                if n < 3 or np.allclose(diff, 0):
                    lo, hi, p = (float(diff.mean()), float(diff.mean()), 1.0) if n else (float('nan'), float('nan'), 1.0)
                else:
                    lo, hi = bootstrap_ci(diff, rng)
                    try:
                        p = float(wilcoxon(vals_g, vals_r).pvalue)
                    except ValueError:
                        p = 1.0

                if lo > 0:
                    explain = f'95%CI 下限>0，{g} 显著高于 {ref}（α=0.05）'
                elif hi < 0:
                    explain = f'95%CI 上限<0，{g} 显著低于 {ref}（α=0.05）'
                else:
                    explain = f'95%CI 含 0，{g} 与 {ref} 差异无统计学意义（α=0.05）'

                spec_g, spec_r = GROUPS_SPEC[g], GROUPS_SPEC[ref]
                row = {
                    '对比类型': kind, '数据集': s, '对比组': g, '参照组': ref, '指标': label,
                    'n_对比组': len(vg), 'n_参照组': len(vr), 'n_匹配': n,
                    '参照组均值': round(float(vals_r.mean()), 6),
                    '对比组均值': round(float(vals_g.mean()), 6),
                    '平均差值_对比组减参照组': round(float(diff.mean()), 6),
                    '差值标准差': round(float(diff.std(ddof=1)), 6),
                    'CI95下限': round(lo, 6), 'CI95上限': round(hi, 6),
                    'Wilcoxon_p值': round(p, 6),
                    'Bootstrap次数': N_BOOT, '随机种子': SEED, '解释': explain,
                    '源文件_对比组_sec': spec_g['sec'].get(s, '按TopCoW/LA/IXI合并'),
                    '源文件_对比组_thin': spec_g['thin'].get(s, '按TopCoW/LA/IXI合并'),
                    '源文件_参照组_sec': spec_r['sec'].get(s, '按TopCoW/LA/IXI合并'),
                    '源文件_参照组_thin': spec_r['thin'].get(s, '按TopCoW/LA/IXI合并'),
                }
                summary.append(row)
                print(f"{s:6s} {g} - {ref:6s} {label:14s} n={n:2d} "
                      f"diff={diff.mean():+.4f} 95%CI=[{lo:+.4f}, {hi:+.4f}] "
                      f"p={p:.4g} | {explain}")

        # 逐例明细（相对 A_基线）
        if ref == REF:
            for s in SETS:
                vals = {label: (pooled(data, g, s, key), pooled(data, REF, s, key))
                        for label, key in METRICS}
                for c in sorted(vals['dice'][0]):
                    item = {'数据集': s, 'case': c, '对比组': g, '参照组': ref}
                    for label, _ in METRICS:
                        vg, vr = vals[label]
                        a, b = vr.get(c, np.nan), vg.get(c, np.nan)
                        item[f'{REF}_{label}'] = '' if np.isnan(a) else round(float(a), 6)
                        item[f'{g}_{label}'] = '' if np.isnan(b) else round(float(b), 6)
                        item[f'{label}差值'] = '' if (np.isnan(a) or np.isnan(b)) else round(float(b - a), 6)
                    details.append(item)

    summary_path = OUT_DIR / 'bootstrap_four_groups_ci.csv'
    with summary_path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    detail_cols = ['数据集', 'case', '对比组', '参照组']
    for g in GROUPS:
        for label, _ in METRICS:
            detail_cols += [f'{REF}_{label}', f'{g}_{label}', f'{label}差值']
    detail_cols = list(dict.fromkeys(detail_cols))
    detail_path = OUT_DIR / 'bootstrap_four_groups_cases.csv'
    with detail_path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=detail_cols)
        w.writeheader()
        w.writerows(details)

    print(f'-> {summary_path} ({len(summary)} rows)')
    print(f'-> {detail_path} ({len(details)} rows)')


if __name__ == '__main__':
    main()
