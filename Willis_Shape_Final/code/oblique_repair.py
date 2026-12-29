"""Additional oblique two-voxel candidates; uses only prediction and MRA."""
import numpy as np
from scipy import ndimage as ndi

from nifti_io import NEIGHBORS
import micro_repair as micro


def seeds_for_oblique(seeds, spacing):
    known = {tuple(sorted(map(tuple, p))) for p in seeds if len(p) == 2}
    band = {tuple(p[0]) for p in seeds if len(p) == 1}
    steps = [s for s in micro.HALF if np.linalg.norm(s * spacing) <= 1.45]
    for origin in sorted(band):
        a = np.asarray(origin)
        for step in steps:
            b = a + step
            pair = (origin, tuple(b))
            if pair[1] in band and pair not in known:
                yield np.stack((a, b))


def complete(original, base, balanced, image, ridge, spacing, seeds):
    cfg = micro.BALANCED
    describe = lambda p: micro.describe(p, original, base, image, ridge, spacing, cfg)
    extra = [e for p in seeds_for_oblique(seeds, spacing) if (e := describe(p)) is not None]
    if not extra:
        return balanced, []
    possible = extra + [e for p in seeds if (e := describe(p)) is not None]
    accepted = []
    out = balanced.copy()
    for event in sorted(extra, key=lambda e: -e['score']):
        xyz = np.asarray(event['patch_xyz'])
        low, high = xyz.min(0) - 1, xyz.max(0) + 2
        box = tuple(slice(a,b) for a,b in zip(low, high))
        if ndi.binary_dilation(out[box] & ~base[box], NEIGHBORS)[tuple((xyz-low).T)].any():
            continue
        if any(other is not event and abs(event['score'] - other['score']) < cfg.ambiguity_margin
               and micro.competing(event, other, base) for other in possible):
            continue
        out[tuple(xyz.T)] = True
        accepted.append(dict(event, origin='oblique_micro'))
    return out, accepted
