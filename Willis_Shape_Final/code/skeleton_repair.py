"""Propose and rank MRA-supported bridges using the predicted skeleton only."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric
from skimage.morphology import skeletonize

from nifti_io import NEIGHBORS

OFFSETS = np.argwhere(NEIGHBORS) - 1
OFFSETS = OFFSETS[np.any(OFFSETS, axis=1)]


@dataclass(frozen=True)
class Settings:
    max_gap_mm: float = 8.0
    max_junction_mm: float = 5.0
    search_width_mm: float = 2.25
    min_anchor_mm3: float = 0.15
    endpoint_fit_mm: float = 2.4
    junction_targets: int = 3
    max_close_gap_mm: float = 5.5
    min_signal_q20: float = 0.31
    min_signal_median: float = 0.57
    min_score: float = 0.48
    image_seeds: bool = False


def normalized(vector):
    return vector / max(1e-9, np.linalg.norm(vector))


def skeleton_tangent(point, point_set, spacing, length):
    chain = [point]
    walked = 0.0
    while walked < length:
        here = chain[-1]
        neighbors = [p for offset in OFFSETS if (p := tuple(here + offset)) in point_set
                     and (len(chain) < 2 or p != chain[-2])]
        if len(neighbors) != 1 or neighbors[0] in chain:
            break
        walked += np.linalg.norm((np.asarray(neighbors[0]) - here) * spacing)
        chain.append(neighbors[0])
    return normalized((np.asarray(point) - np.mean(chain[1:], axis=0)) * spacing) if len(chain) > 1 else np.zeros(3)


def proposals(prediction, spacing, cfg):
    components, _ = ndi.label(prediction, NEIGHBORS)
    sizes = np.bincount(components.ravel()) * np.prod(spacing)
    eligible = sizes >= cfg.min_anchor_mm3
    eligible[0] = False
    core = skeletonize(eligible[components], method="lee")
    degree = ndi.convolve(core.astype(np.uint8), NEIGHBORS) - core.astype(np.uint8)
    points = np.argwhere(core & (degree == 1))
    spine = np.argwhere(core & (degree >= 2))
    point_set = set(map(tuple, np.argwhere(core)))
    directions = {tuple(p): skeleton_tangent(tuple(p), point_set, spacing, cfg.endpoint_fit_mm) for p in points}
    if len(points):
        for i, j in cKDTree(points * spacing).query_pairs(cfg.max_gap_mm, output_type="ndarray"):
            yield points[i], points[j], directions[tuple(points[i])], directions[tuple(points[j])], "endpoint"
    nearby_spine = (cKDTree(spine * spacing).query_ball_point(points * spacing, cfg.max_junction_mm)
                    if len(spine) and len(points) else ())
    for endpoint, nearby in zip(points, nearby_spine):
        if not nearby:
            continue
        direction = directions[tuple(endpoint)]
        targets = spine[nearby]
        delta = (targets - endpoint) * spacing
        distance = np.linalg.norm(delta, axis=1)
        # Exclude the endpoint's own nearby stalk, but allow a locally separate
        # target belonging to the same global component around the Willis ring.
        low = np.maximum(endpoint - np.ceil(cfg.max_junction_mm / spacing).astype(int), 0)
        high = np.minimum(endpoint + np.ceil(cfg.max_junction_mm / spacing).astype(int) + 1, prediction.shape)
        box = tuple(slice(a, b) for a, b in zip(low, high))
        local, _ = ndi.label(prediction[box], NEIGHBORS)
        own = local[tuple(endpoint - low)]
        same_global = components[tuple(targets.T)] == components[tuple(endpoint)]
        same_crop = local[tuple((targets - low).T)] == own
        alignment = (delta @ direction) / distance
        rank = distance + (1 - alignment) * 1.35
        chosen = []
        for i in np.argsort(rank):
            if same_global[i] and same_crop[i]:
                continue
            candidate = targets[i]
            if any(np.linalg.norm((candidate - p) * spacing) < 1.4 for p in chosen):
                continue
            chosen.append(candidate)
            yield endpoint, candidate, direction, np.zeros(3), "junction"
            if len(chosen) == cfg.junction_targets:
                break
    yield from close_branches(np.argwhere(core), degree, directions, spacing, cfg)


def close_branches(points, degree, directions, spacing, cfg):
    """Find close sections of the skeleton whose graph route is long or absent."""
    if len(points) < 2:
        return
    physical = points * spacing
    pairs = cKDTree(physical).query_pairs(cfg.max_close_gap_mm, output_type="ndarray")
    if not len(pairs):
        return
    lengths = np.linalg.norm(physical[pairs[:, 0]] - physical[pairs[:, 1]], axis=1)
    adjacent = np.max(np.abs(points[pairs[:, 0]] - points[pairs[:, 1]]), axis=1) <= 1
    edges = pairs[adjacent]
    graph = coo_matrix((lengths[adjacent], (edges[:, 0], edges[:, 1])),
                       shape=(len(points), len(points))).tocsr()
    intermediate = degree[tuple(points.T)] > 1
    probes = ~adjacent & (intermediate[pairs[:, 0]] | intermediate[pairs[:, 1]])
    pairs, lengths = pairs[probes], lengths[probes]
    if not len(pairs):
        return
    eligible = np.zeros(len(pairs), dtype=bool)
    for first in range(0, len(points), 64):
        stop = min(first + 64, len(points))
        selected = (pairs[:, 0] >= first) & (pairs[:, 0] < stop)
        if not selected.any():
            continue
        costs = dijkstra(graph, directed=False, indices=np.arange(first, stop), limit=10.5)
        ends = pairs[selected]
        eligible[selected] = costs[ends[:, 0] - first, ends[:, 1]] >= 1.45 * lengths[selected] + 1.9
    centers = []
    for i in np.argsort(lengths):
        if not eligible[i]:
            continue
        a, b = pairs[i]
        first, second = points[a], points[b]
        center = (physical[a] + physical[b]) / 2
        if any(np.linalg.norm(center - prior) < 1.1 for prior in centers):
            continue
        centers.append(center)
        side_a, side_b = directions.get(tuple(first)), directions.get(tuple(second))
        if side_a is None and side_b is not None:
            first, second, side_a, side_b = second, first, side_b, side_a
        yield (first, second, side_a if side_a is not None else np.zeros(3), np.zeros(3),
               "junction" if side_a is not None else "close_branches")
        if len(centers) >= 32:
            break


def vessel_response(image, spacing):
    """Local bright-ridge response at two physical scales, in MRA intensity units."""
    response = np.zeros_like(image)
    for scale in (0.45, 0.85):
        inner = ndi.gaussian_filter(image, np.maximum(0.5, scale / spacing))
        outer = ndi.gaussian_filter(image, np.maximum(0.75, 2.25 * scale / spacing))
        np.maximum(response, inner - outer, out=response)
    return response


def image_proposals(prediction, image, ridge, spacing):
    """Use bright ridges outside the binary mask to look for opposing contacts."""
    if not prediction.any() or not (~prediction).any():
        return
    distance = ndi.distance_transform_edt(~prediction, sampling=spacing)
    background = np.percentile(image[~prediction], 60)
    anchor_scale = np.percentile(image[prediction], 65) - background
    if anchor_scale <= 0:
        return
    scale = np.maximum(1, np.ceil(0.9 / spacing).astype(int))
    in_band = ~prediction & (distance <= 3.6) & (image >= background + 0.25 * anchor_scale)
    strength = np.where(in_band, ridge, 0)
    peaks = ((strength >= 0.045 * anchor_scale) &
             (strength == ndi.maximum_filter(strength, size=2 * scale + 1)))
    points = np.argwhere(peaks)
    rank = strength[tuple(points.T)]
    offsets = np.ceil(4.5 / spacing).astype(int)
    emitted = set()
    for peak in points[np.argsort(-rank)[:100]]:
        low = np.maximum(peak - offsets, 0)
        high = np.minimum(peak + offsets + 1, prediction.shape)
        box = tuple(slice(a, b) for a, b in zip(low, high))
        coords = np.argwhere(prediction[box])
        delta = (coords + low - peak) * spacing
        lengths = np.linalg.norm(delta, axis=1)
        inside = lengths <= 4.5
        if not inside.any():
            continue
        coords, delta, lengths = coords[inside], delta[inside], lengths[inside]
        local_pred = np.zeros_like(prediction[box])
        local_pred[tuple(coords.T)] = True
        labels, count = ndi.label(local_pred, NEIGHBORS)
        if count < 2:
            continue
        groups = labels[tuple(coords.T)]
        contacts = []
        for label in range(1, count + 1):
            members = np.flatnonzero(groups == label)
            if len(members) * np.prod(spacing) < 0.12:
                continue
            nearest = members[np.argmin(lengths[members])]
            contacts.append(nearest)
        for i, first in enumerate(contacts):
            for second in contacts[i + 1:]:
                if delta[first] @ delta[second] > -0.23 * lengths[first] * lengths[second]:
                    continue
                a, b = coords[[first, second]] + low
                if np.linalg.norm((a - b) * spacing) > 8.0:
                    continue
                key = tuple(sorted((tuple(a), tuple(b))))
                if key not in emitted:
                    emitted.add(key)
                    yield a, b, peak


def search_bridge(first, second, tangent_a, tangent_b, kind, pred, image, ridge, spacing, radius, cfg):
    width = cfg.search_width_mm
    margin = np.ceil((width + 1.5) / spacing).astype(int)
    low = np.maximum(0, np.minimum(first, second) - margin)
    high = np.minimum(pred.shape, np.maximum(first, second) + margin + 1)
    box = tuple(slice(a, b) for a, b in zip(low, high))
    start, end = first - low, second - low
    mask, signal, local_ridge = pred[box], image[box], ridge[box]
    grid = np.moveaxis(np.indices(mask.shape), 0, -1)
    delta = (grid - start) * spacing
    step = (end - start) * spacing
    gap = np.linalg.norm(step)
    progress = np.einsum("...i,i->...", delta, step) / gap**2
    radial = np.linalg.norm(delta - np.clip(progress, 0, 1)[..., None] * step, axis=-1)
    tube = radial <= max(width, spacing.max())
    labels, _ = ndi.label(mask & tube, NEIGHBORS)
    anchors = labels[tuple(start)], labels[tuple(end)]
    if anchors[0] == anchors[1]:
        return "already_connected", None
    if any(np.min(np.minimum(point, np.asarray(pred.shape) - 1 - point) * spacing) < 0.30
           for point in (first, second)):
        return "near_crop_edge", None
    background = signal[(radial <= width + 1.2) & ~mask]
    if len(background) < 8:
        return "no_background", None
    background_median, background_high = np.percentile(background, [45, 80])
    contrast = []
    for anchor, point in zip(anchors, (start, end)):
        vicinity = np.linalg.norm((grid - point) * spacing, axis=-1) <= max(1.3, spacing.max() * 1.4)
        contrast.append(float(np.percentile(signal[vicinity & (labels == anchor)], 65) - background_median))
    low_contrast, high_contrast = sorted(contrast)
    if low_contrast <= max(1e-6, 0.45 * (background_high - background_median), 0.19 * high_contrast):
        return "weak_anchors", None
    signal_scale = max(low_contrast, 0.52 * high_contrast)
    relative = (signal - background_median) / signal_scale
    ridge_score = np.clip(local_ridge / (0.25 * signal_scale), 0, 1.5)
    border = np.min(np.minimum(grid + low, np.asarray(pred.shape) - 1 - grid - low), axis=-1) > 0
    valid = tube & border & (np.isin(labels, anchors) | (~mask & ((relative + 0.28 * ridge_score) >= 0.24)))
    if not (valid[tuple(start)] and valid[tuple(end)]):
        return "near_crop_edge", None
    cost = (1.0 + 1.8 * np.maximum(0, 1 - relative) + 0.80 * np.maximum(0, 1 - ridge_score)
            + 0.65 * (radial / width)**2)
    cost[~valid] = np.inf
    search = MCP_Geometric(cost, sampling=tuple(spacing))
    cumulative, _ = search.find_costs([tuple(start)], [tuple(end)])
    if not np.isfinite(cumulative[tuple(end)]):
        return "no_supported_path", None
    route = np.asarray(search.traceback(tuple(end)))
    missing = np.flatnonzero(~mask[tuple(route.T)])
    if not len(missing) or (np.diff(missing) != 1).any():
        return "multiple_or_empty_gaps", None
    route = route[missing[0] - 1:missing[-1] + 2]
    new = route[1:-1]
    path_mm = route * spacing
    length = float(np.linalg.norm(np.diff(path_mm, axis=0), axis=1).sum())
    direct = np.linalg.norm(path_mm[-1] - path_mm[0])
    if length > min(cfg.max_gap_mm * 1.45, 1.65 * direct + 0.9):
        return "detour", None
    q20, median = map(float, np.percentile(relative[tuple(new.T)], [20, 50]))
    tubular = float(np.median(ridge_score[tuple(new.T)]))
    if q20 + 0.16 * tubular < cfg.min_signal_q20 or median + 0.13 * tubular < cfg.min_signal_median:
        return "weak_path", None
    start_dir = normalized(path_mm[min(3, len(path_mm) - 1)] - path_mm[0])
    end_dir = normalized(path_mm[max(0, len(path_mm) - 4)] - path_mm[-1])
    facing = tangent_a @ start_dir
    if kind == "endpoint":
        facing = (facing + tangent_b @ end_dir) / 2
    r_a, r_b = radius[tuple(first)], radius[tuple(second)]
    caliber_ratio = min(r_a, r_b) / max(r_a, r_b)
    score = (0.45 * min(1.2, median) + 0.22 * min(1, q20) + 0.13 * min(1, tubular)
             + 0.15 * facing + (0.08 * caliber_ratio if kind == "endpoint" else -0.035)
             - 0.10 * (length / direct - 1) - 0.017 * length)
    if score < cfg.min_score:
        return "low_path_score", None
    path = np.zeros_like(mask)
    path[tuple(new.T)] = True
    expand = min(0.75, 0.64 * min(r_a, r_b))
    distance = ndi.distance_transform_edt(~path, sampling=spacing)
    patch = path | ((distance <= expand) & (relative >= max(0.52, 0.72 * median)) & ~mask & tube & border)
    patches, _ = ndi.label(patch, NEIGHBORS)
    patch = patches == patches[tuple(new[0])]
    for fill in (patch, path):
        touched = ndi.binary_dilation(fill, structure=NEIGHBORS) & mask
        if set(labels[touched]) == set(anchors):
            return "supported_path", {
                "start": first.tolist(), "end": second.tolist(), "kind": kind,
                "gap_mm": float(gap), "length_mm": length, "score": float(score),
                "relative_q20": q20, "relative_median": median, "tubular_response": tubular,
                "center": (new[len(new) // 2] + low).tolist(), "path_xyz": (new + low).tolist(),
                "patch_xyz": (np.argwhere(fill) + low).tolist(),
                "contact_xyz": [(np.argwhere(touched & (labels == anchor)) + low).tolist() for anchor in anchors],
            }
    return "third_segment", None


def complete(prediction, image, spacing, ridge, cfg=Settings(), image_seed_support=None):
    radius = ndi.distance_transform_edt(prediction, sampling=spacing)
    proposed, compatible, diagnostics = [], [], Counter()
    seen = set()
    for first, second, tangent_a, tangent_b, kind in proposals(prediction, spacing, cfg):
        key = tuple(sorted((tuple(first), tuple(second))))
        if key in seen:
            continue
        seen.add(key)
        status, event = search_bridge(first, second, tangent_a, tangent_b, kind,
                                      prediction, image, ridge, spacing, radius, cfg)
        candidate = {"start": first.tolist(), "end": second.tolist(), "kind": kind, "status": status}
        if event is not None:
            candidate["contact_xyz"] = event["contact_xyz"]
        proposed.append(candidate)
        diagnostics[status] += 1
        if event is not None:
            compatible.append(event)
    if cfg.image_seeds:
        for first, second, peak in image_proposals(prediction, image, ridge, spacing):
            key = tuple(sorted((tuple(first), tuple(second))))
            if key in seen:
                continue
            seen.add(key)
            status, event = search_bridge(first, second, np.zeros(3), np.zeros(3), "image_seed",
                                          prediction, image, ridge, spacing, radius, cfg)
            if event is not None:
                path = np.asarray(event["path_xyz"])
                seed_distance = np.linalg.norm((path - peak) * spacing, axis=1).min()
                if seed_distance > 1.1 or event["relative_q20"] < 0.47 or event["score"] < 0.60:
                    status, event = "ridge_guard", None
                elif image_seed_support is not None and image_seed_support[tuple(path.T)].mean() < 0.5:
                    status, event = "no_cross_model_support", None
                else:
                    compatible.append(event)
            candidate = {"start": first.tolist(), "end": second.tolist(), "kind": "image_seed",
                         "seed": peak.tolist(), "status": status}
            if event is not None:
                candidate["contact_xyz"] = event["contact_xyz"]
            proposed.append(candidate)
            diagnostics[f"image_{status}"] += 1
    result = prediction.copy()
    accepted, used = [], set()
    for event in sorted(compatible, key=lambda e: (e["kind"] == "image_seed", -e["score"])):
        start, end = tuple(event["start"]), tuple(event["end"])
        if ((event["kind"] in ("junction", "endpoint") and start in used)
                or (event["kind"] == "endpoint" and end in used)):
            diagnostics["conflicting_candidate"] += 1
            continue
        patch = np.asarray(event["patch_xyz"])
        low = np.maximum(patch.min(axis=0) - 1, 0)
        high = np.minimum(patch.max(axis=0) + 2, prediction.shape)
        box = tuple(slice(a, b) for a, b in zip(low, high))
        occupied = result[box] & ~prediction[box]
        if (ndi.binary_dilation(occupied, structure=NEIGHBORS)[tuple((patch - low).T)]).any():
            diagnostics["overlapping_bridge"] += 1
            continue
        result[tuple(patch.T)] = True
        if event["kind"] in ("junction", "endpoint"):
            used.add(start)
        if event["kind"] == "endpoint":
            used.add(end)
        accepted.append(event)
    diagnostics["accepted"] = len(accepted)
    return result, accepted, proposed, diagnostics
