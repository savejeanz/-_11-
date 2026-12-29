"""Compare image-only bridge proposals, then score against binary manual masks."""
import argparse
from collections import Counter
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

SOURCE = Path(__file__).resolve().parents[1]
from gap_evaluation import reference_gaps, score_gap
from nifti_io import NEIGHBORS, check, find_crop, load_overlay, read_nifti, save_mask, scaled_intensity
import skeleton_repair as sr
import micro_repair
import oblique_repair

CFG = sr.Settings(image_seeds=True)
PILOT = {"TOPCOW_005", "TOPCOW_020", "TOPCOW_034", "TOPCOW_046", "TOPCOW_050",
         "TOPCOW_070", "TOPCOW_133", "TOPCOW_137", "TOPCOW_165"}
MERGED = {"IXI": "ext_ixi_merged", "LA": "ext_la_merged", "TopCoW": "pred_gt_merged"}
RETRY = {"weak_path", "low_path_score", "no_supported_path", "ridge_guard", "weak_anchors"}


def key(a, b):
    return tuple(sorted((tuple(a), tuple(b))))


def multiscale_tube(image, spacing):
    """Bright tube response and its axis in physical coordinates."""
    best = np.zeros_like(image)
    axis = np.zeros((*image.shape, 3), dtype=np.float32)
    for scale in (0.55, 0.85):
        sigma = np.maximum(0.75, scale / spacing)
        h = np.empty((*image.shape, 3, 3), dtype=np.float32)
        for i in range(3):
            for j in range(i, 3):
                order = [0, 0, 0]
                order[i] += 1
                order[j] += 1
                h[..., i, j] = h[..., j, i] = (
                    ndi.gaussian_filter(image, sigma, order=order) * scale**2 / (spacing[i] * spacing[j]))
        val, vec = np.linalg.eigh(h)
        ordering = np.argsort(np.abs(val), axis=-1)
        x, y, z = np.moveaxis(np.take_along_axis(val, ordering, axis=-1), -1, 0)
        eps = 1e-7
        tubular = np.sqrt(np.abs(y * z)) * np.exp(-0.5 * (x / (0.50 * np.sqrt(np.abs(y*z)) + eps))**2)
        tubular *= 1 - np.exp(-0.5 * (y / (0.50 * z - eps))**2)
        tubular[(y >= 0) | (z >= 0)] = 0
        improved = tubular > best
        best[improved] = tubular[improved]
        axis[improved] = np.take_along_axis(vec, ordering[..., :1, None].swapaxes(-1, -2), axis=-1)[..., 0][improved]
    return best, axis


def axial_candidates(original, image, tube, axis, spacing):
    distance = ndi.distance_transform_edt(~original, sampling=spacing)
    background = ndi.gaussian_filter(image, 1.6 / spacing)
    contrast = image - background
    scale = np.percentile(contrast[original], 65)
    tube_scale = np.percentile(tube[original], 55)
    if min(scale, tube_scale) <= 0:
        return
    pool = (distance > 0.30) & (distance <= 2.6) & (contrast > 0.18 * scale) & (tube > 0.18 * tube_scale)
    strength = np.where(pool, (tube / tube_scale) * np.clip(contrast / scale, 0, 1.5), 0)
    window = 2 * np.maximum(1, np.ceil(0.65 / spacing).astype(int)) + 1
    points = np.argwhere((strength > 0) & (strength == ndi.maximum_filter(strength, size=window)))
    order = np.argsort(-strength[tuple(points.T)])
    cloud = np.argwhere(original)
    tree = sr.cKDTree(cloud * spacing)
    seen = set()
    for p in points[order[:140]]:
        local = cloud[tree.query_ball_point(p * spacing, 3.2)]
        if len(local) < 2:
            continue
        delta = (local - p) * spacing
        proj = delta @ axis[tuple(p)]
        side = np.sqrt(np.maximum(0, np.sum(delta**2, axis=1) - proj**2))
        radial = side <= 0.62 + 0.16 * np.abs(proj)
        contacts = []
        for sign in (1, -1):
            inds = np.flatnonzero(radial & (sign * proj >= 0.25))
            if len(inds):
                score = np.abs(proj[inds]) + 1.8 * side[inds]
                contacts.append(local[inds[np.argmin(score)]])
        if len(contacts) != 2 or np.linalg.norm((contacts[0] - contacts[1]) * spacing) > 5.5:
            continue
        pair = key(*contacts)
        if pair not in seen:
            seen.add(pair)
            yield *contacts, p


def extend(original, base, candidates, image, ridge, spacing, variant):
    radius = ndi.distance_transform_edt(original, sampling=spacing)
    old = {key(row["start"], row["end"]): row for row in candidates}
    proposals = []
    allow_extra = variant in ("anchors", "both")
    allow_tube = variant in ("tube", "both")
    allow_axial = variant == "axis_seeds"
    if allow_tube and not any(row["status"] in RETRY for row in candidates) and not allow_extra:
        return base, []
    if allow_tube or allow_axial:
        tube, axis = multiscale_tube(image, spacing)
        augmented = np.maximum(ridge, tube * 1.65)
        softer = replace(CFG, min_signal_q20=0.27, min_signal_median=0.51, min_score=0.45)
    if allow_axial:
        seed_cfg = replace(CFG, min_signal_q20=0.28, min_signal_median=0.52, min_score=0.46)
        for a, b, seed in axial_candidates(original, image, tube, axis, spacing):
            if key(a, b) in old and old[key(a, b)]["status"] == "supported_path":
                continue
            _, trial = sr.search_bridge(a, b, np.zeros(3), np.zeros(3), "image_seed",
                                        original, image, augmented, spacing, radius, seed_cfg)
            if trial is None:
                continue
            path = np.asarray(trial["path_xyz"])
            if np.linalg.norm((path - seed) * spacing, axis=1).min() > 0.80:
                continue
            direction = sr.normalized((b - a) * spacing)
            coherence = np.abs(axis[tuple(path.T)] @ direction)
            if ((coherence >= 0.60).mean() < 0.75 or trial["relative_q20"] < 0.24
                    or trial["relative_median"] < 0.47):
                continue
            trial["patch_xyz"] = trial["path_xyz"]
            trial["origin"] = "axis_seed"
            proposals.append(trial)
    # The broader list is used only for additional endpoint-to-branch candidates.
    wider = replace(CFG, junction_targets=7) if allow_extra else CFG
    seen = set()
    for a, b, ta, tb, kind in (() if allow_axial else sr.proposals(original, spacing, wider)):
        pair = key(a, b)
        delta = (b - a) * spacing
        length = np.linalg.norm(delta)
        if pair in seen or length > 6.0:
            continue
        seen.add(pair)
        previous = old.get(pair)
        if previous and previous["kind"] != kind:
            continue
        if previous is None:
            if not allow_extra or kind != "junction" or length > 5 or np.dot(ta, delta / length) < 0.15:
                continue
            _, result = sr.search_bridge(a, b, ta, tb, kind, original, image, ridge, spacing, radius, CFG)
            if result is not None:
                result["origin"] = "extra_anchor"
                proposals.append(result)
            continue
        if not allow_tube or previous["status"] not in RETRY:
            continue
        _, result = sr.search_bridge(a, b, ta, tb, kind, original, image, augmented, spacing, radius, softer)
        if result is None:
            continue
        path = np.asarray(result["path_xyz"])
        track = np.vstack((np.asarray(result["contact_xyz"][0])[0], path, np.asarray(result["contact_xyz"][1])[0]))
        direction = (track[2:] - track[:-2]) * spacing
        direction /= np.maximum(1e-9, np.linalg.norm(direction, axis=1, keepdims=True))
        coherence = np.abs(np.einsum("ij,ij->i", direction, axis[tuple(path.T)]))
        if ((coherence >= 0.55).mean() < 0.75 or result["relative_q20"] < 0.13
                or result["relative_median"] < 0.40):
            continue
        # Grow no extra boundary voxels in the weak-signal pass.
        result["patch_xyz"] = result["path_xyz"]
        result["origin"] = "tube_retry"
        proposals.append(result)
    revised, accepted = base.copy(), []
    used = set()
    for event in sorted(proposals, key=lambda e: -e["score"]):
        a, b = tuple(event["start"]), tuple(event["end"])
        if a in used or b in used:
            continue
        patch = np.asarray(event["patch_xyz"])
        low = np.maximum(patch.min(axis=0) - 1, 0)
        high = np.minimum(patch.max(axis=0) + 2, original.shape)
        box = tuple(slice(a, b) for a, b in zip(low, high))
        occupied = revised[box] & ~original[box]
        if ndi.binary_dilation(occupied, structure=NEIGHBORS)[tuple((patch - low).T)].any():
            continue
        # Restrict additions to candidates with two existing contacts.
        shell = np.zeros_like(original[box])
        shell[tuple((patch - low).T)] = True
        dilated = ndi.binary_dilation(shell, structure=NEIGHBORS)
        if not all(any(np.all(p >= low) and np.all(p < high)
                       and dilated[tuple(p - low)]
                       for p in np.asarray(contact)) for contact in event["contact_xyz"]):
            continue
        revised[tuple(patch.T)] = True
        used.update((a, b))
        accepted.append(event)
    return revised, accepted


def make_overlay(original, mask, gt):
    added = mask & ~original
    overlay = original.astype(np.uint8) + 2 * gt.astype(np.uint8)
    overlay[added & gt] = 16
    overlay[added & ~gt] = 17
    return overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["pilot", "check", "all"])
    parser.add_argument("variants", nargs="*", choices=["anchors", "tube", "both", "axis_seeds", "micro", "micro_balanced", "micro_oblique"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((SOURCE / "data/case_manifest.json").read_text(encoding="utf8"))
    pilots = set(PILOT)
    for name in ("IXI", "LA"):
        cases = [row["case"] for row in manifest if row["dataset"] == name]
        pilots.update(sorted(cases, key=lambda s: hashlib.sha256(s.encode()).digest())[:6])
    with (SOURCE / "results/baseline_gaps.csv").open(encoding="utf-8-sig") as f:
        known = {(r["group"], r["case"], int(r["gap"])): r["connected"] == "1" for r in csv.DictReader(f)}
    selected = [row for row in manifest if args.split == "all" or (row["case"] in pilots) == (args.split == "pilot")]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    cases, gaps, patches = [], [], []
    for i, row in enumerate(selected, 1):
        name, subset = row["case"], row["dataset"]
        mra_header, mra_shape, mra_affine, image = read_nifti(SOURCE / row["roi_image"], data=True)
        image = scaled_intensity(mra_header, image)
        for group in ("A", "B"):
            filename = f"{name}.nii.gz"
            pred_path = SOURCE / "data" / "predictions" / group / subset / filename
            pred, spacing, header = load_overlay(pred_path)
            _, shape, affine = read_nifti(pred_path)
            check(pred.max() <= 1 and mra_shape == shape and
                  find_crop(mra_shape, mra_affine, shape, affine) is not None, f"Prediction mismatch: {name}")
            original = pred > 0
            ridge = sr.vessel_response(image, spacing)
            base, _, candidates, _ = sr.complete(original, image, spacing, ridge, CFG)
            models = {"P1": (base, [])}
            if any(v.startswith("micro") for v in args.variants):
                seeds = list(micro_repair.matching_seed_pairs(base, image, ridge, spacing))
            for v in args.variants:
                if v.startswith("micro"):
                    cfg = micro_repair.STRICT if v == "micro" else micro_repair.BALANCED
                    balanced, events = micro_repair.complete(original, base, image, ridge, spacing, seeds, cfg)
                    if v == 'micro_oblique':
                        balanced, oblique = oblique_repair.complete(original, base, balanced, image, ridge, spacing, seeds)
                        events = events + oblique
                    models[v] = balanced, events
                else:
                    models[v] = extend(original, base, candidates, image, ridge, spacing, v)
            folder = Path(group) / subset / filename
            for variant, (mask, _) in models.items():
                check(np.all(mask[base]), "A trial removed a baseline voxel")
                save_mask(out / variant / "binary" / folder, mask, header)
            # No reference is opened until every prediction for this group/case has been saved.
            ref_path = SOURCE / "data/reference_overlays" / group / subset / filename
            raw, _, _ = load_overlay(ref_path)
            _, ref_shape, ref_affine = read_nifti(ref_path)
            check(ref_shape == shape and find_crop(ref_shape, ref_affine, shape, affine) is not None
                  and np.array_equal((raw & 1) != 0, original), f"Invalid reference overlay: {ref_path}")
            gt = (raw & 2) != 0
            centerline = skeletonize(gt, method="lee")
            gt_distance = ndi.distance_transform_edt(~gt, sampling=spacing)
            ref_gaps, _ = reference_gaps(original, gt, centerline, spacing)
            historical = {k[2]: v for k, v in known.items() if k[:2] == (group, name)}
            check(len(ref_gaps) == len(historical), f"Gap count mismatch: {group}/{name}")
            for variant, (mask, events) in models.items():
                repaired = mask & ~original
                extra = mask & ~base
                flags = []
                for gap in ref_gaps:
                    number = gap.detail["gap"]
                    connected = score_gap(gap, original, mask, gt)
                    if variant == "P1":
                        check(connected == historical[number], f"P1 score mismatch: {group}/{name}/{number}")
                    flags.append(connected)
                    new_on_gt = repaired[gap.box] & gt[gap.box]
                    near = ndi.distance_transform_edt(~new_on_gt, sampling=spacing) <= 0.40 if new_on_gt.any() else new_on_gt
                    restored = int((near & gap.missing_core).sum())
                    gaps.append(dict(group=group, dataset=subset, case=name, gap=number,
                                     span_mm=gap.detail["span_mm"], center=gap.detail["center"],
                                     variant=variant, connected=int(connected), base_connected=int(historical[number]),
                                     missing_centerline=gap.detail["centerline_voxels"], restored_centerline=restored))
                for event in events:
                    coords = np.asarray(event["patch_xyz"])
                    values = gt_distance[tuple(coords.T)]
                    patches.append(dict(group=group, dataset=subset, case=name, variant=variant,
                                        origin=event["origin"], center=event["center"], length_mm=event["length_mm"],
                                        support=event.get("support"), ridge_support=event.get("ridge_support"),
                                        extension=event.get("extension"), opposing=event.get("opposing"),
                                        voxels=len(values), in_gt=int((values == 0).sum()),
                                        outside_gt=int((values > 0).sum()), farther_than_05_mm=int((values > 0.5).sum()),
                                        max_distance_mm=float(values.max())))
                save_mask(out / variant / "PCST" / folder, make_overlay(original, mask, gt), header)
                cases.append(dict(group=group, dataset=subset, case=name, variant=variant, gaps=len(ref_gaps),
                                  connected=sum(flags), gt_added=int((repaired & gt).sum()),
                                  outside_gt=int((repaired & ~gt).sum()), extra_gt=int((extra & gt).sum()),
                                  extra_outside=int((extra & ~gt).sum()),
                                  extra_far=int((extra & (gt_distance > 0.5)).sum()), extra_patches=len(events)))
        print(f"{args.split}: {i}/{len(selected)} {name}", flush=True)
    for filename, rows in (("cases", cases), ("gaps", gaps), ("patches", patches)):
        if rows:
            with (out / f"{filename}.csv").open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    for variant in ("P1", *args.variants):
        selected_cases = [r for r in cases if r["variant"] == variant]
        selected_gaps = [r for r in gaps if r["variant"] == variant]
        fields = ("gaps", "connected", "gt_added", "outside_gt", "extra_gt", "extra_outside", "extra_far", "extra_patches")
        print(variant, dict(Counter({k: sum(r[k] for r in selected_cases) for k in fields})),
              "gained", sum(r["connected"] > r["base_connected"] for r in selected_gaps),
              "lost", sum(r["connected"] < r["base_connected"] for r in selected_gaps), flush=True)


if __name__ == "__main__":
    main()

