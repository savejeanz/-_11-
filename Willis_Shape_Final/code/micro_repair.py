"""Add one- or two-voxel bridges using only per-group mask geometry and MRA."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi

from nifti_io import NEIGHBORS

OFFSETS = np.argwhere(NEIGHBORS) - 1
OFFSETS = OFFSETS[np.any(OFFSETS, axis=1)]
HALF = OFFSETS[[tuple(p) > (0, 0, 0) for p in OFFSETS]]


@dataclass(frozen=True)
class Settings:
    min_extension: float = 0.45
    min_support: float = 0.52
    min_ridge: float = 0.05
    max_step_mm: float = 2.25
    min_angle: float = 0.35
    ambiguity_margin: float = 0.12


STRICT = Settings()
BALANCED = Settings(min_extension=0.28, min_support=0.42, min_ridge=0.035,
                    ambiguity_margin=0.10)


def paired_slices(shape, shift):
    return (tuple(slice(max(0, -d), n - max(0, d)) for n, d in zip(shape, shift)),
            tuple(slice(max(0, d), n - max(0, -d)) for n, d in zip(shape, shift)))


def matching_seed_pairs(base, image, ridge, spacing):
    # Conservative prefilter: nearly touching foreground on opposite sides and
    # some image support. Component and signal tests below make final decisions.
    if not base.any():
        return
    background = ndi.gaussian_filter(image, np.maximum(0.7, 1.45 / spacing))
    contrast = image - background
    reference = float(np.percentile(contrast[base], 65))
    if reference <= 0:
        return
    band = (~base & ndi.binary_dilation(base, structure=NEIGHBORS) &
            (contrast > 0.045 * reference) & (ridge > 0.012 * reference))
    for ax in range(3):
        sl = [slice(None)] * 3
        for edge in (0, -1):
            sl[ax] = edge
            band[tuple(sl)] = False
    for step in np.vstack((np.zeros((1, 3), dtype=int), HALF)):
        x, y = paired_slices(base.shape, step)
        valid = band[x] & band[y]
        if np.any(step):
            # Require a second contact beyond the two gap voxels. This excludes
            # tangential pairs along a single surface before the local graph check.
            straight = np.zeros_like(base)
            a, b = paired_slices(base.shape, 3 * step)
            straight[a] = base[a] & base[b]
            c, d = paired_slices(base.shape, step)
            with_foreground = np.zeros_like(base)
            with_foreground[d] = straight[c]
            valid &= with_foreground[x]
        start = np.maximum(0, -step)
        for a in np.argwhere(valid) + start:
            yield a[None, :] if not np.any(step) else np.stack((a, a + step))


def describe(points, original, base, image, ridge, spacing, cfg):
    if np.linalg.norm((points[-1] - points[0]) * spacing) > cfg.max_step_mm:
        return None
    pad = np.maximum(2, np.ceil(2.1 / spacing).astype(int))
    low = np.maximum(points.min(axis=0) - pad, 0)
    high = np.minimum(points.max(axis=0) + pad + 1, base.shape)
    box = tuple(slice(a, b) for a, b in zip(low, high))
    local = base[box]
    coords = points - low
    patch = np.zeros_like(local)
    patch[tuple(coords.T)] = True
    shell = ndi.binary_dilation(patch, NEIGHBORS) & local
    labels, _ = ndi.label(local, NEIGHBORS)
    ids = np.unique(labels[shell])
    if len(ids) != 2 or not original[box][shell].all():
        return None
    if len(points) == 2 and any(
        len(np.unique(labels[tuple(slice(k - 1, k + 2) for k in p)])) != 2 for p in coords
    ):
        return None
    touches = [np.argwhere(shell & (labels == label)) for label in ids]
    grid = np.moveaxis(np.indices(local.shape), 0, -1)
    delta = (grid - coords.mean(axis=0)) * spacing
    dist = np.linalg.norm(delta, axis=-1)
    img, rid = image[box], ridge[box]
    bg = img[(dist <= 2.2) & ~local & ~patch]
    if len(bg) < 8:
        return None
    bg50, bg75 = np.percentile(bg, [50, 75])
    near = [np.argwhere((labels == label) & (dist <= 2.2)) for label in ids]
    if min(map(len, near)) < 2:
        return None
    signal = [float(np.percentile(img[tuple(n.T)], 65) - bg50) for n in near]
    small, large = sorted(signal)
    if small <= max(1e-6, 0.55 * (bg75 - bg50), 0.16 * large):
        return None
    scale = max(small, 0.52 * large)
    support = float((img[tuple(coords.T)].min() - bg50) / scale)
    ridge_support = float(rid[tuple(coords.T)].min() / scale)
    if support < cfg.min_support or ridge_support < cfg.min_ridge:
        return None
    center = coords.mean(axis=0)
    contact_vectors = [(t.mean(axis=0) - center) * spacing for t in touches]
    outward = [(n.mean(axis=0) - t.mean(axis=0)) * spacing for n, t in zip(near, touches)]
    normalize = lambda v: v / max(1e-9, np.linalg.norm(v))
    a, b = (normalize(v) for v in contact_vectors)
    opposing = float(-a @ b)
    extension = min(float(normalize(v) @ direction) for v, direction in zip(outward, (a, b)))
    if opposing < cfg.min_angle or extension < cfg.min_extension:
        return None
    score = (0.46 * min(support, 1.2) + 0.22 * min(ridge_support * 3, 1)
             + 0.18 * extension + 0.14 * opposing - 0.05 * (len(points) - 1))
    contacts = [list(map(tuple, t + low)) for t in touches]
    return dict(kind="micro", origin="micro", score=score, center=points[0].tolist(),
                patch_xyz=points.tolist(), contact_xyz=contacts, length_mm=float(
                    min(np.linalg.norm((np.asarray(p) - q) * spacing)
                        for p in contacts[0] for q in contacts[1])),
                support=support, ridge_support=ridge_support, extension=extension, opposing=opposing)


def competing(first, second, shape):
    p = np.asarray(first["patch_xyz"])
    q = np.asarray(second["patch_xyz"])
    if np.abs(p[:, None] - q).max(axis=-1).min() > 1:
        return False
    contacts = [set(map(tuple, x)) for x in first["contact_xyz"]]
    others = [set(map(tuple, x)) for x in second["contact_xyz"]]
    # Treat nearby parallel bridges for the same two local segments as one route.
    low = np.maximum(np.minimum(p.min(axis=0), q.min(axis=0)) - 2, 0)
    high = np.minimum(np.maximum(p.max(axis=0), q.max(axis=0)) + 3, shape.shape)
    box = tuple(slice(a, b) for a, b in zip(low, high))
    labels, _ = ndi.label(shape[box], NEIGHBORS)
    ids = lambda sets: [{int(labels[tuple(np.asarray(t) - low)]) for t in s
                         if np.all(np.asarray(t) >= low) and np.all(np.asarray(t) < high)} - {0} for s in sets]
    ab, cd = ids(contacts), ids(others)
    same = ((ab[0] & cd[0]) and (ab[1] & cd[1])) or ((ab[0] & cd[1]) and (ab[1] & cd[0]))
    return not same


def complete(original, base, image, ridge, spacing, seeds, cfg):
    result = base.copy()
    proposals = [r for p in seeds if (r := describe(p, original, base, image, ridge, spacing, cfg))]
    buckets = defaultdict(set)
    for i, event in enumerate(proposals):
        for q in event["patch_xyz"]:
            for delta in np.vstack((np.zeros((1, 3), dtype=int), OFFSETS)):
                buckets[tuple(q + delta)].add(i)
    ambiguous = set()
    for i, event in enumerate(proposals):
        nearby = set().union(*(buckets[tuple(p)] for p in event["patch_xyz"]))
        for j in nearby:
            if j <= i:
                continue
            other = proposals[j]
            if (abs(event["score"] - other["score"]) < cfg.ambiguity_margin and competing(event, other, base)):
                ambiguous.update((i, j))
    accepted = []
    for i, event in sorted(enumerate(proposals), key=lambda item: -item[1]["score"]):
        if i in ambiguous:
            continue
        pts = np.asarray(event["patch_xyz"])
        low, high = pts.min(axis=0) - 1, pts.max(axis=0) + 2
        box = tuple(slice(a, b) for a, b in zip(low, high))
        if (ndi.binary_dilation(result[box] & ~base[box], NEIGHBORS)[tuple((pts - low).T)]).any():
            continue
        result[tuple(pts.T)] = True
        accepted.append(event)
    return result, accepted
