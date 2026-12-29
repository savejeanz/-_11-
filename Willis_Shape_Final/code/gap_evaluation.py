"""Measure local gaps against the labeled reference, separately from repair."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from nifti_io import NEIGHBORS


VESSELS = {
    1: "基底动脉（BA）", 2: "右大脑后动脉（R-PCA）", 3: "左大脑后动脉（L-PCA）",
    4: "右颈内动脉（R-ICA）", 5: "右大脑中动脉（R-MCA）", 6: "左颈内动脉（L-ICA）",
    7: "左大脑中动脉（L-MCA）", 8: "右后交通动脉（R-PCom）", 9: "左后交通动脉（L-PCom）",
    10: "前交通动脉（ACom）", 11: "右大脑前动脉（R-ACA）", 12: "左大脑前动脉（L-ACA）",
    15: "第三支大脑前动脉 A2 段（3rd-A2）",
}


@dataclass
class Gap:
    box: tuple
    corridor: np.ndarray
    missing_core: np.ndarray
    anchors: np.ndarray
    before_groups: np.ndarray
    detail: dict


def reference_gaps(prediction, reference, core, spacing):
    """A gap is a missing reference-centerline island with distinct surviving local anchors."""
    matches = prediction & ((reference > 0) |
                            (ndi.distance_transform_edt(reference == 0, sampling=spacing) <= 0.35))
    distance, index = ndi.distance_transform_edt(~matches, sampling=spacing, return_indices=True)
    missing = core & (distance > 0.40)
    gap_labels, _ = ndi.label(missing, NEIGHBORS)
    excluded = {"one_or_no_anchor": 0, "edge": 0, "already_locally_connected": 0,
                "complex_junction": 0}
    gaps = []
    for number, bounds in enumerate(ndi.find_objects(gap_labels), 1):
        low = np.array([s.start for s in bounds])
        high = np.array([s.stop for s in bounds])
        if np.any(low == 0) or np.any(high == prediction.shape):
            excluded["edge"] += 1
            continue
        pad = np.ceil(3.2 / spacing).astype(int)
        low = np.maximum(low - pad, 0)
        high = np.minimum(high + pad, prediction.shape)
        box = tuple(slice(a, b) for a, b in zip(low, high))
        missing_core = gap_labels[box] == number
        rim = ndi.binary_dilation(missing_core, structure=NEIGHBORS) & core[box] & ~missing[box]
        rim_global = np.argwhere(rim) + low
        if len(rim_global) < 2:
            excluded["one_or_no_anchor"] += 1
            continue
        anchors = np.unique(index[(slice(None), *rim_global.T)].T, axis=0) - low
        ref_distance = ndi.distance_transform_edt(reference[box] == 0, sampling=spacing)
        core_distance = ndi.distance_transform_edt(~missing_core, sampling=spacing)
        corridor = (ref_distance <= 0.40) & (core_distance <= max(2.2, 2 * spacing.max()))
        local, _ = ndi.label(prediction[box] & corridor, NEIGHBORS)
        groups = local[tuple(anchors.T)]
        keep = groups != 0
        anchors, groups = anchors[keep], groups[keep]
        if len(anchors) < 2:
            excluded["one_or_no_anchor"] += 1
            continue
        if len(set(groups)) < 2:
            excluded["already_locally_connected"] += 1
            continue
        if len(set(groups)) > 2:
            excluded["complex_junction"] += 1
            continue
        points = np.argwhere(missing_core)
        center = points[np.argmin(np.linalg.norm((points - points.mean(axis=0)) * spacing, axis=1))]
        labels = reference[box][missing_core]
        present = sorted(map(int, np.unique(labels)))
        dominant = int(np.bincount(labels.astype(int)).argmax())
        detail = {"gap": len(gaps) + 1, "center": (center + low).tolist(),
                  "anchors": [(anchors[groups == group] + low).tolist() for group in sorted(set(groups))],
                  "class_id": dominant, "vessel": VESSELS[dominant],
                  "classes": present, "centerline_voxels": len(points),
                  "span_mm": round(float(np.linalg.norm(np.ptp(points, axis=0) * spacing)), 3)}
        gaps.append(Gap(box, corridor, missing_core, anchors, groups, detail))
    return gaps, excluded


def score_gap(gap, original, repaired, reference):
    box = gap.box
    local, _ = ndi.label(repaired[box] & gap.corridor, NEIGHBORS)
    new = repaired[box] & ~original[box]
    contacts = local[tuple(gap.anchors.T)]
    restored = np.unique(contacts)
    if len(restored) != 1 or not restored[0]:
        return False
    added = (local == restored[0]) & new
    missing_vicinity = ndi.binary_dilation(gap.missing_core, structure=NEIGHBORS)
    on_reference = added & (reference[box] > 0)
    return bool((on_reference & missing_vicinity).any() and np.count_nonzero(on_reference) >= 0.50 * added.sum())
