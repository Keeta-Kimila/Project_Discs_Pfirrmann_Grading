"""Semantic prediction -> SPIDER-style instance map (EXPERIMENTS.md section 3, "Instance extraction").

Output ids follow SPIDER: vertebrae 1, 2, ... bottom-up; canal 100; discs 201, 202, ... bottom-up.
"""
import numpy as np
from scipy import ndimage

from . import config as C

_CONN26 = np.ones((3, 3, 3), bool)
ATTACH_MM = 10.0     # leftover vertebra pieces closer than this to an assigned vertebra join it
BIG_SEED_MM3 = 3000.0  # body seeds smaller than this (a lumbar body is ~30,000 mm3) may join a nearby large seed
ATTACH_SMALL_MM = 25.0  # leftover pieces smaller than BIG_SEED_MM3 (e.g. spinous-process tips) join a vertebra this close
DROOP_LEVELS = 0.25  # attach="level": posterior elements sit this fraction of one level below their body's mid-plane


def _components(mask, spacing, min_mm3):
    lab, n = ndimage.label(mask, structure=_CONN26)
    if n == 0:
        return lab, []
    sizes = np.bincount(lab.ravel())[1:] * float(np.prod(spacing))
    keep = [i + 1 for i in range(n) if sizes[i] >= min_mm3]
    return lab, keep


def _number_bottom_up(lab, keep, first_id, out):
    """Write components into `out`, numbered by centroid position along S (axis 1), lowest first.
    Returns {component label: output id}."""
    if not keep:
        return {}
    flat = np.flatnonzero(lab)
    vals = lab.ravel()[flat]
    s_idx = np.unravel_index(flat, lab.shape)[1]
    cnt = np.bincount(vals, minlength=max(keep) + 1)
    cent_s = (np.bincount(vals, weights=s_idx, minlength=max(keep) + 1) / np.maximum(cnt, 1))[keep]
    mapping = {}
    for k, comp in enumerate(np.array(keep)[np.argsort(cent_s)]):
        out[lab == comp] = first_id + k
        mapping[int(comp)] = first_id + k
    return mapping


def renumber(inst):
    """Re-number an instance map bottom-up per class (what extraction would output for these objects)."""
    out = np.zeros(inst.shape, np.int16)
    out[inst == 100] = 100
    for lo, hi, first in [(1, 99, 1), (200, 299, 201)]:
        m = np.where((inst >= lo) & (inst <= hi), inst, 0)
        ids = [int(i) for i in np.unique(m) if i]
        _number_bottom_up(m, ids, first, out)
    return out


def slice_propagated(mask):
    """Vertebra components that do not chain through the facet joints.

    With ~3.3 mm sagittal slices, the posterior elements of neighbouring vertebrae overlap from one slice to the
    next, so plain 3D connected components merge the whole column even on a *perfect* mask (found by A0).
    Within one sagittal slice vertebrae are separate. So: 2D components per slice (8-connected); the
    slice with the largest area starts one instance per component; moving outwards one slice at a time, each
    2D component joins the instance it overlaps most in the previous slice, or starts a new one.
    """
    L = mask.shape[0]
    lab2d = np.zeros(mask.shape, np.int32)
    n2d = []
    for i in range(L):
        lab2d[i], n = ndimage.label(mask[i], structure=np.ones((3, 3), bool)); n2d.append(n)
    out = np.zeros(mask.shape, np.int32)
    if not any(n2d):
        return out, []
    mid = int(np.argmax(mask.sum(axis=(1, 2))))
    next_id = 1
    for c in range(1, n2d[mid] + 1):
        out[mid][lab2d[mid] == c] = next_id; next_id += 1
    for order in (range(mid + 1, L), range(mid - 1, -1, -1)):
        for i in order:
            prev = out[i - 1] if i > mid else out[i + 1]
            for c in range(1, n2d[i] + 1):
                m = lab2d[i] == c
                ov = np.bincount(prev[m], minlength=1)
                ov[0] = 0
                if ov.max() > 0:
                    out[i][m] = int(np.argmax(ov))
                else:
                    out[i][m] = next_id; next_id += 1
    return out, list(range(1, next_id))


def _level_target(piece_idx, planes, gap):
    """Vertebra whose tilted body mid-plane, carried back to the piece, best fits a piece drooping DROOP_LEVELS below it.

    planes: {label: (slope, intercept)} of S (mm) as a line in P (mm). piece_idx: (s_mm, p_mm) of the piece's centre.
    """
    s_mm, p_mm = piece_idx
    labels = list(planes)
    expected = np.array([planes[k][0] * p_mm + planes[k][1] - DROOP_LEVELS * gap for k in labels])
    return labels[int(np.argmin(np.abs(expected - s_mm)))]


def _body_planes(body, out, spacing):
    """Per vertebra label: line S = slope * P + intercept (mm) through its body voxels, so tilt is taken into account."""
    planes = {}
    for k in np.unique(out[body]):
        if k == 0:
            continue
        _, s_i, p_i = np.nonzero(body & (out == k))
        if len(s_i) < 50 or np.ptp(p_i) == 0:
            continue
        slope, icpt = np.polyfit(p_i * spacing[2], s_i * spacing[1], 1)
        slope = float(np.clip(slope, -0.8, 0.8))
        planes[int(k)] = (slope, float((s_i * spacing[1]).mean() - slope * (p_i * spacing[2]).mean()))
    return planes


def body_seeded(vmask, canal, spacing, min_body_mm3, attach="level", log=None):
    """Vertebra instances seeded by vertebral bodies.

    Bodies of neighbouring vertebrae never touch (a disc lies between them), but posterior elements do, across
    slices. So: (1) body = vertebra voxels anterior to the canal's front edge (per height S, from the canal mask);
    (2) 3D components of the body voxels are the seeds; (3) every other vertebra voxel takes the label of the
    nearest seed voxel *in its own sagittal slice*, within its own 2D component (the pedicle joins arch and body
    in-plane); (4) components with no seed in their slice (far-lateral pieces) take the label they overlap most in
    the neighbouring slice, sweeping outwards; anything still unassigned becomes its own instance.
    Falls back to slice_propagated() if no canal is predicted.

    attach="level" (default): a leftover piece behind the canal's front edge joins the vertebra picked by _level_target;
    all other pieces join the nearest vertebra. Spinous processes droop, so the nearest vertebra is often the one below.
    attach="nearest": the previous rule, every piece joins the nearest vertebra. attach=False: no fragment attachment
    (small seed -> large seed, leftover piece -> vertebra); pieces become instances of their own. The last two are
    sensitivity checks only (EXPERIMENTS.md 3).
    log: optional list; every attachment appends {kind, label, mm3, dist_mm, vox (flat voxel indices)}.
    """
    if not canal.any():
        return slice_propagated(vmask)
    L, S, P = vmask.shape
    ls, ss, ps = np.nonzero(canal)
    front = np.full(S, np.nan)
    for s in np.unique(ss):
        front[s] = np.percentile(ps[ss == s], 5)
    ok = ~np.isnan(front)
    front = np.interp(np.arange(S), np.nonzero(ok)[0], front[ok])
    body = vmask & (np.arange(P)[None, None, :] < front[None, :, None])
    seeds, n = ndimage.label(body)                       # 6-connected: bodies are separated by discs
    if n:
        sizes = np.bincount(seeds.ravel())[1:] * float(np.prod(spacing))
        tiny = np.nonzero(sizes < min_body_mm3)[0] + 1
        seeds[np.isin(seeds, tiny)] = 0
        # A body can break into small bits where the canal-front cut crosses it; a small seed joins the nearest
        # large seed within ATTACH_MM, otherwise it stays its own (e.g. a partial vertebra at the image edge).
        big = np.nonzero(sizes >= BIG_SEED_MM3)[0] + 1
        small = np.setdiff1d(np.nonzero(sizes >= min_body_mm3)[0] + 1, big)
        if attach and len(big) and len(small):
            bigmask = np.isin(seeds, big)
            dist, idx = ndimage.distance_transform_edt(~bigmask, sampling=spacing, return_indices=True)
            near = seeds[tuple(idx)]
            s_idx = np.indices(seeds.shape)[1]
            for sid in small:
                m = seeds == sid
                if dist[m].min() > ATTACH_MM:
                    continue
                target = np.bincount(near[m][dist[m] <= ATTACH_MM]).argmax()
                s_small, s_big = s_idx[m], s_idx[seeds == target]
                # same height band only: a separate (partial) vertebra lies above/below, across a disc
                if s_small.min() <= s_big.max() and s_small.max() >= s_big.min():
                    seeds[m] = target
                    if log is not None:
                        log.append({"kind": "seed", "label": int(target), "mm3": float(m.sum() * np.prod(spacing)),
                                    "dist_mm": float(dist[m].min()), "vox": np.flatnonzero(m)})
    out = np.zeros(vmask.shape, np.int32)
    lab2d = [ndimage.label(vmask[i], structure=np.ones((3, 3), bool)) for i in range(L)]
    pending = []
    for i in range(L):
        lab, n2 = lab2d[i]
        sd = seeds[i]
        boxes = ndimage.find_objects(lab)
        for c in range(1, n2 + 1):
            box = boxes[c - 1]
            m = lab[box] == c
            sdb = np.where(m, sd[box], 0)                # seeds *within this component* (cropped to its box)
            if sdb.any():
                _, (ja, jb) = ndimage.distance_transform_edt(sdb == 0, return_indices=True)
                ob = out[i][box]
                ob[m] = sdb[ja, jb][m]
            else:
                pending.append((i, c))
    mid = int(np.argmax(vmask.sum(axis=(1, 2))))
    next_id = int(seeds.max()) + 1
    for _ in range(L):                                   # sweep outwards until nothing changes
        changed = False
        for i, c in sorted(pending, key=lambda t: abs(t[0] - mid)):
            m = lab2d[i][0] == c
            if out[i][m].any():
                continue
            ov = np.zeros(next_id + 1, int)
            for j in (i - 1, i + 1):
                if 0 <= j < L:
                    ov += np.bincount(out[j][m], minlength=next_id + 1)[: next_id + 1]
            ov[0] = 0
            if ov.max() > 0:
                out[i][m] = int(np.argmax(ov)); changed = True
        if not changed:
            break
    # Leftover pieces (e.g. a spinous-process tip alone in a midline slice) join the nearest assigned vertebra in 3D
    # if it is within ATTACH_MM; only pieces farther away become instances of their own. Without this, A0 showed
    # 13/65 val series shifting their numbering on *perfect* masks (fragments numbered as extra vertebrae).
    left = vmask & (out == 0)
    if attach and left.any() and out.any():
        dist, idx = ndimage.distance_transform_edt(out == 0, sampling=spacing, return_indices=True)
        near = out[tuple(idx)]
        comps, nc = ndimage.label(left, structure=_CONN26)
        vox_mm3 = float(np.prod(spacing))
        planes = _body_planes(body, out, spacing) if attach == "level" else {}
        if len(planes) >= 2:
            icpts = sorted(planes[k][1] + planes[k][0] * np.nonzero(body)[2].mean() * spacing[2] for k in planes)
            gap = float(np.median(np.diff(icpts)))
        for c in range(1, nc + 1):
            m = comps == c
            d = dist[m]
            small = m.sum() * vox_mm3 < BIG_SEED_MM3
            if d.min() <= ATTACH_MM or (small and d.min() <= ATTACH_SMALL_MM):
                tgt = int(np.bincount(near[m][d <= d.min() + 1e-6]).argmax())   # whole piece joins one vertebra
                if len(planes) >= 2:
                    _, s_i, p_i = np.nonzero(m)
                    if p_i.mean() >= front[int(round(s_i.mean()))]:          # posterior elements only
                        tgt = _level_target((s_i.mean() * spacing[1], p_i.mean() * spacing[2]), planes, gap)
                out[m] = tgt
                if log is not None:
                    log.append({"kind": "leftover", "label": tgt, "mm3": float(m.sum() * vox_mm3),
                                "dist_mm": float(d.min()), "vox": np.flatnonzero(m)})
    rest, nr = ndimage.label(vmask & (out == 0), structure=_CONN26)
    for c in range(1, nr + 1):
        out[rest == c] = next_id; next_id += 1
    return out, [int(i) for i in np.unique(out) if i]


def cc_instances(sem, spacing, min_mm3=None, attach="level", log=None):
    """B0 instance extraction: body-seeded vertebrae (see body_seeded), 3D connected components (26-connectivity)
    for discs, small-component removal, bottom-up numbering; the canal is its largest component.

    sem: (L, S, P) semantic map with config.VERT / DISC / CANAL; spacing: mm along (L, S, P).
    attach / log: see body_seeded. In `log`, "label" is replaced by "pred_id", the output vertebra id the piece joined.
    """
    min_mm3 = min_mm3 or C.MIN_COMPONENT_MM3
    out = np.zeros(sem.shape, np.int16)
    raw_log = [] if log is not None else None
    lab, ids = body_seeded(sem == C.VERT, sem == C.CANAL, spacing, min_mm3[C.VERT] / 2, attach, raw_log)
    if ids:
        sizes = np.bincount(lab.ravel(), minlength=max(ids) + 1) * float(np.prod(spacing))
        ids = [i for i in ids if sizes[i] >= min_mm3[C.VERT]]
    mapping = _number_bottom_up(lab, ids, 1, out)
    if log is not None:
        for e in raw_log:   # a seed merged in step 1 may have been relabelled later; take its final label
            e["pred_id"] = mapping.get(int(np.bincount(lab.ravel()[e["vox"]]).argmax()), 0)
            del e["label"]
            log.append(e)
    lab, keep = _components(sem == C.DISC, spacing, min_mm3[C.DISC])
    _number_bottom_up(lab, keep, 201, out)
    lab, n = ndimage.label(sem == C.CANAL, structure=_CONN26)
    if n:
        out[lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))] = 100   # largest canal component only
    return out
