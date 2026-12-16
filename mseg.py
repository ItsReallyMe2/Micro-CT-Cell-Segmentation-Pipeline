"""
mseg.py - core functions of the meristem micro-CT cell segmentation pipeline.

All intensities are in noise units:  z = (grey - background_mean) / background_noise_sigma,
measured per scan by 00_calibrate.py. All lengths are in voxels.

Method (one route for all tissue):
  1. band-pass (difference-of-Gaussians) seeds on the locally flattened image  -> one seed per dark blob
  2. seeded watershed on the smoothed flattened image                          -> "pieces"
  3. lumen merge: two touching pieces are ONE cell if a lumen passes through their interface with a neck of at
     least min_neck voxels and at least TAU times the smaller piece's lumen radius. "Lumen" = darker than
     lumen_cap_frac x the local bright reference of the tissue; dense tissue has no lumen voxels, so nothing is
     merged there.
  4. per-cell evidence: seed SNR, weakest-wall height (persistence), lumen fraction, pieces merged
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')        # parallelism is over blocks (one process per core), not inside numpy
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

DEFAULTS = dict(
    peel=4,            # voxels removed from the tissue surface before seeding (fuzzy organ edge)
    flatten_sigma=6.0, # tissue-only local mean subtracted before the band-pass
    dog_small=1.5, dog_large=3.5,   # band-pass scales (dark blob ~7-11 voxels)
    seed_min_dist=3,   # minimum seed spacing
    seed_k=1.0,        # seed threshold in units of band-pass noise measured in empty background
    height_sigma=1.0,  # smoothing of the watershed height map
    compactness=0.01,
    lumen_cap_frac=0.4,  # lumen must be darker than this fraction of the local bright reference of the tissue
    lumen_t=5.0,       # absolute cap (smoothed z) used only when no bright reference is supplied
    floor_sigma=1.5,   # smoothing used to read each piece's floor (slightly stronger than lumen_sigma: less noise bias)
    max_pass_rise=None,  # optional stricter lumen definition: also within this many noise sigmas of the piece's floor
                       #   (None = off). Tested: it over-splits large stem cells and chops air spaces into false cells.
    lumen_sigma=1.0,
    tau=0.7,           # neck rule: merge if neck >= tau * smaller lumen radius
    min_neck=2.0,      # ... and the neck radius is at least this many voxels (narrower passages are below the
                       #   resolution limit and are mostly weak spots in a wall, not lumen)
    min_cell=40,       # pieces smaller than this are absorbed by the neighbour with the largest contact
    min_contact=5,
    wall_t_pred=0.5,   # with a boundary-probability map: lumen = map below this
)


def edt(mask, threads=1):
    try:
        import edt as _edt
        return _edt.edt(np.ascontiguousarray(mask), parallel=int(threads)).astype(np.float32)
    except Exception:
        return ndi.distance_transform_edt(mask).astype(np.float32)


def flatten(z, organ, sigma):
    """z minus its local mean computed from tissue voxels only (normalised convolution)."""
    w = ndi.gaussian_filter(organ.astype(np.float32), sigma)
    mu = ndi.gaussian_filter(z * organ, sigma) / np.maximum(w, 1e-3)
    return np.where(organ, z - mu, 0).astype(np.float32)


def interface_reduce(lab, val_a, mode):
    """For every pair of touching labels return (a, b, contact_voxel_faces, reduced value).
    mode 'max_of_min': max over the interface of min(v_a, v_b)   (widest lumen passage)
    mode 'min_of_max': min over the interface of max(v_a, v_b)   (lowest pass over a ridge)
    mode 'mean_of_max': mean over the interface of max(v_a, v_b)"""
    K = int(lab.max()) + 1
    keys, vals = [], []
    for ax in range(3):
        a = [slice(None)] * 3; b = [slice(None)] * 3
        a[ax] = slice(0, -1); b[ax] = slice(1, None); a = tuple(a); b = tuple(b)
        la, lb = lab[a], lab[b]
        m = (la != lb) & (la > 0) & (lb > 0)
        la = la[m].astype(np.int64); lb = lb[m].astype(np.int64)
        keys.append(np.minimum(la, lb) * K + np.maximum(la, lb))
        va, vb = val_a[a][m], val_a[b][m]
        vals.append(np.minimum(va, vb) if mode == 'max_of_min' else np.maximum(va, vb))
    keys = np.concatenate(keys); vals = np.concatenate(vals)
    if len(keys) == 0:
        z = np.zeros(0, np.int64); return z, z, z, np.zeros(0, np.float32)
    o = np.argsort(keys, kind='stable'); keys = keys[o]; vals = vals[o]
    first = np.r_[True, keys[1:] != keys[:-1]]; idx = np.flatnonzero(first)
    cnt = np.diff(np.r_[idx, len(keys)])
    if mode == 'max_of_min':
        red = np.maximum.reduceat(vals, idx)
    elif mode == 'min_of_max':
        red = np.minimum.reduceat(vals, idx)
    else:
        red = np.add.reduceat(vals, idx) / cnt
    uk = keys[idx]
    return uk // K, uk % K, cnt, red.astype(np.float32)


class UF:
    def __init__(self, n): self.p = np.arange(n)
    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]; x = p[x]
        return x
    def roots(self): return np.array([self.find(i) for i in range(len(self.p))])


def segment_block(z, organ, dog_noise, cfg=None, pred=None, return_pieces=False, bright=None, seg_mask=None, keep_rim=False):
    """z: float32 block in noise units; organ: bool tissue mask; pred: optional boundary map 0..1.
    bright: local bright reference of the tissue (same shape as z, see bright_reference); if given, the lumen cap
    is lumen_cap_frac x bright (organs differ in overall brightness), otherwise the absolute lumen_t is used.
    seg_mask: optional bool mask of where cells may be created (peel mode 'erode'); it replaces the default
    seed-free rim of c['peel'] voxels, or, with keep_rim, is applied in addition to that rim (erosion limited to
    some regions: elsewhere the surface is treated as in a normal run). The flattening always uses `organ`.
    Returns labels (int32, 0 = background) and a dict of per-label arrays (index = label id)."""
    c = dict(DEFAULTS); c.update(cfg or {})
    if seg_mask is not None and keep_rim:
        tissue = seg_mask & (ndi.binary_erosion(organ, iterations=c['peel']) if c['peel'] > 0 else organ)
    elif seg_mask is not None:
        tissue = seg_mask & organ
    else:
        tissue = ndi.binary_erosion(organ, iterations=c['peel']) if c['peel'] > 0 else organ
    empty = (np.zeros(z.shape, np.int32), {})
    if not tissue.any():
        return empty
    flat = flatten(z, organ, c['flatten_sigma'])
    dog = ndi.gaussian_filter(flat, c['dog_large']) - ndi.gaussian_filter(flat, c['dog_small'])
    seeds = peak_local_max(dog, min_distance=c['seed_min_dist'], threshold_abs=c['seed_k'] * dog_noise,
                           labels=tissue.astype(np.int32), exclude_border=False)
    if len(seeds) == 0:
        return empty
    markers = np.zeros(z.shape, np.int32); markers[tuple(seeds.T)] = np.arange(1, len(seeds) + 1)
    height = ndi.gaussian_filter(flat, c['height_sigma'])
    pieces = watershed(height, markers, mask=tissue, compactness=c['compactness'])
    K = len(seeds) + 1
    idx = np.arange(K)
    seed_snr = np.zeros(K, np.float32); seed_snr[1:] = dog[tuple(seeds.T)] / dog_noise

    # ---- lumen geometry. A voxel is lumen if its smoothed intensity is below lumen_cap_frac x the local bright
    #      reference of the tissue (relative, so dimly stained organs are treated like bright ones). Dense tissue
    #      lies above that level everywhere and therefore has no lumen. Enclosed air spaces are lumen throughout
    #      and come out as single oversize objects.
    zs = ndi.gaussian_filter(z, c['lumen_sigma'])
    floor = np.asarray(ndi.minimum(ndi.gaussian_filter(z, c['floor_sigma']), pieces, index=idx), np.float32); floor[0] = 0
    if pred is not None:
        lumen = (pred < c['wall_t_pred']) & tissue
    else:
        if bright is not None:
            cap = np.zeros(K, np.float32); cap[1:] = c['lumen_cap_frac'] * bright[tuple(seeds.T)]
        else:
            cap = np.full(K, c['lumen_t'], np.float32)
        level = cap if c['max_pass_rise'] is None else np.minimum(cap, floor + c['max_pass_rise'])
        level[0] = -1e9
        lumen = zs < level[pieces]
        # fill pin-holes made by noise: a non-lumen voxel with >= 22 of 26 lumen neighbours (a voxel inside a
        # one-voxel-thick wall has at most 18) becomes lumen
        nb = ndi.uniform_filter(lumen.astype(np.float32), 3) * 27.0 - lumen
        lumen |= (nb >= 21.5) & (pieces > 0); del nb
    dts = ndi.gaussian_filter(np.minimum(edt(lumen), 1e4), 0.7) * lumen   # cap: a block that is all lumen has no finite distance
    peak = np.asarray(ndi.maximum(dts, pieces, index=idx), np.float32); peak[0] = 0
    vol = np.bincount(pieces.ravel(), minlength=K)
    a, b, cnt, neck = interface_reduce(pieces, dts, 'max_of_min')
    _, _, _, passz = interface_reduce(pieces, zs, 'min_of_max')          # lowest point of the ridge between two pieces
    pass_rise = passz - np.maximum(floor[a], floor[b])

    # ---- merge, in descending neck order (merge tree of the lumen distance transform). Two pieces are one cell if
    #      (1) the lumen passes through their interface with a neck >= tau x the smaller lumen radius, and
    #      (2) optionally (max_pass_rise set) the lowest pass between them is no higher than that above the floor.
    uf = UF(K); cpeak = peak.copy()
    for i in np.argsort(-neck):
        if neck[i] < c['min_neck']:
            break
        if c['max_pass_rise'] is not None and pass_rise[i] > c['max_pass_rise']:
            continue
        ra, rb = uf.find(a[i]), uf.find(b[i])
        if ra == rb:
            continue
        if neck[i] >= c['tau'] * min(cpeak[ra], cpeak[rb]):
            uf.p[rb] = ra; cpeak[ra] = max(cpeak[ra], cpeak[rb])
    # ---- absorb tiny pieces into the neighbour with the largest contact
    root = uf.roots(); cvol = np.bincount(root, weights=vol, minlength=K)
    order = np.argsort(-cnt)
    for i in order:
        ra, rb = uf.find(a[i]), uf.find(b[i])
        if ra == rb:
            continue
        if cvol[ra] < c['min_cell'] or cvol[rb] < c['min_cell']:
            small, big = (ra, rb) if cvol[ra] < cvol[rb] else (rb, ra)
            uf.p[small] = big; cvol[big] += cvol[small]; cvol[small] = 0
    root = uf.roots(); root[0] = 0
    uniq, new = np.unique(root, return_inverse=True)          # new[old piece id] -> compact cell id, 0 stays 0
    labels = new[pieces].astype(np.int32)
    n = len(uniq)

    # ---- per-cell evidence
    n_pieces = np.bincount(new, minlength=n); n_pieces[0] = 0
    snr = np.zeros(n, np.float32); np.maximum.at(snr, new, seed_snr)
    lum_frac = np.bincount(labels.ravel(), weights=lumen.ravel(), minlength=n) / np.maximum(np.bincount(labels.ravel(), minlength=n), 1)
    depth = np.asarray(ndi.minimum(height, labels, index=np.arange(n)), np.float32)
    a2, b2, cnt2, passh = interface_reduce(labels, height, 'min_of_max')
    ok = cnt2 >= c['min_contact']
    lowest_pass = np.full(n, np.inf, np.float32)
    np.minimum.at(lowest_pass, a2[ok], passh[ok]); np.minimum.at(lowest_pass, b2[ok], passh[ok])
    persistence = np.where(np.isfinite(lowest_pass), lowest_pass - depth, np.nan).astype(np.float32)
    n_neigh = np.bincount(np.r_[a2[ok], b2[ok]], minlength=n)
    # representative point of every cell = seed of its member piece with the highest SNR (deterministic)
    best = np.zeros(n, np.int64); bs = np.full(n, -1.0)
    for pid in range(1, K):
        cid = new[pid]
        if cid and seed_snr[pid] > bs[cid]:
            bs[cid] = seed_snr[pid]; best[cid] = pid
    rep = np.zeros((n, 3), np.int32); rep[1:] = seeds[best[1:] - 1]
    info = dict(rep=rep, n_pieces=n_pieces, seed_snr=snr, lumen_frac=lum_frac.astype(np.float32),
                persistence=persistence, n_neigh=n_neigh, lumen_radius=np.asarray(ndi.maximum(dts, labels, index=np.arange(n)), np.float32))
    if return_pieces:
        info['pieces'] = pieces
    return labels, info


# =============================================================================================
# shared utilities (I/O, configuration, blocks)
# =============================================================================================
import json, os, sys, time

PIPELINE_DEFAULTS = dict(
    crop=None,               # "z0:z1,y0:y1,x0:x1" in voxels of the input stack, or null for the whole stack
    crop_region=None,        # turned box of crop_napari.py: {"axis": a, "polygon": [[r, c], ...]} = outline in the plane of the
                             #   two other axes, in voxels of the input stack, valid for every position along axis a. `crop`
                             #   is then the straight box around it. Cells are kept when their centre point lies inside.
                             #   Optional "range": [from, to] along axis a (voxels of the input stack).
    crop_margin=0,           # voxels ('full' = up to the whole stack): masks and segmentation work on the crop box enlarged
                             #   by this much on every side, and cells are kept when their centre point lies inside the
                             #   original box. For a box that cuts through tissue, above all a thin one: the tissue mask
                             #   takes dark space that touches the border of its box for outside air.
    voxel_size_um=1.0,       # UNKNOWN for these scans: set when calibrated; 1.0 means "voxels"
    # --- peeling of the outer layers (REFERENCE.md: "Peeling the outer layers")
    peel_mode='none',        # 'none' | 'layers' (whole cell layers, at export) | 'depth' (cells by depth, at export)
                             #   | 'erode' (tissue eroded before segmentation)
    peel_n=0.0,              # layers: number of cell layers; depth and erode: voxels
    peel_air=False,          # True: enclosed air spaces (oversize objects) count as outside, like the outer surface
    peel_class='all',        # where to peel: 'all' | 'objects_only' | 'unresolved' (objects_only + transition), judged by
                             #   the wall class of the tissue BENEATH the surface (see peel_class_depth)
    peel_max_tier=0,         # layers / depth only: peel a cell only if its evidence tier is <= this (0 = off)
    peel_class_depth=16.0,   # voxels: closer to the surface than this, the wall response is read from the nearest
                             #   interior point of the same organ (the organ edge itself raises the response)
    # --- calibration
    calib_cube=160, calib_n_cubes=4,
    # --- masks
    dark_t=2.5,              # 2x max-pooled, smoothed z below this = dark; dark space connected to the stack border = outside
    min_organ_vox=5000,      # tissue components smaller than this (native voxels) are dropped
    mask_refine=False,       # --tight-mask: let the outside advance into dark space that the first mask kept as tissue
    mask_refine_frac=0.4,    #   ... dark = below this fraction of the local bright level of the tissue (never below dark_t)
    mask_refine_width=4.0,   #   ... without depth limit only through channels at least this many voxels wide (protects
                             #       lumens behind thin walls)
    mask_refine_trim=4.0,    #   ... and, through any opening, at most this many voxels deep (trims the blur halo)
    dark_cell_level=0.5,     # verification: a voxel is 'bright' above this fraction of the local bright reference
    dark_cell_share=0.2,     # verification: cells with a smaller share of bright voxels that reach the outside through
                             #   such cells are flagged dark_cell (space between organs, not tissue)
    drop_dark_cells=False,   # --drop-dark-cells: leave flagged cells out of the exported stacks
    tube_thin=16.0,          # sample tube = structure thinner than this (voxels) that persists along z on a large circle
    tube_persist=0.85,       #   ... present in at least this fraction of the slices of a z-band
    tube_min_radius_frac=0.35,  # ... with radius of at least this fraction of the smaller in-plane stack size
    tube_margin=8.0,         # everything from this many voxels inside the tube wall outward is discarded
    tube_cover=0.6,          # the thin structure must cover this share of the fitted circle, or the fit is rejected
    min_component_mean_z=4.0,   # tissue components must be on average this many noise sigmas above background
    organ_tau=0.85,          # touching organs are split where the neck is narrower than organ_tau x the smaller organ radius
    organ_min_radius=12.0,   # organ cores need at least this inscribed radius (native voxels)
    # --- confidence class from wall contrast
    resp_sigmas=[1.2, 1.62, 2.187, 2.952, 3.986, 5.381, 7.264, 9.806], resp_k=1.35, resp_window=8.0,
    class_thresholds=[0.75, 1.2],   # objects-only | transition | walls-resolved (cross-band calibration, see REFERENCE.md)
    # --- blocks
    block=256, halo=64,      # block core and overlap (voxels); halo must exceed ~2 diameters of the largest cell
    workers=0,               # 0 = one per core, reduced automatically if RAM would not suffice
    ram_fraction=0.75,       # share of physical RAM the block workers may use together
    fill_surface=True,       # grow surface cells through the peeled rim to the tissue surface (cells are flagged)
    near_surface_depth=10.0,
    bright_window=16.0,      # window (voxels) of the local bright reference of the tissue
    max_cell_volume=40000,   # voxels (~35^3); larger objects are not single cells (mostly enclosed air spaces) -> flagged oversize
    max_lumen_radius=20.0,   # voxels; a wider lumen is an air cavity, not a cell -> flagged oversize
    surface_area=True,
    # --- optional second opinion (s02b_validate.py): cells are scored against Cellpose or another tool's labels
    validate='none',         # 'none' | 'clear' (transition + walls_resolved) | 'unresolved' (objects_only + transition) | 'dense' | 'all'
    cp_scale=2,              # each block is enlarged this many times before Cellpose (1, 2 or 3); cost grows with scale^3
    cp_model=None,           # model name or path; None = the default of the installed Cellpose (version 4: Cellpose-SAM)
    cp_norm='auto',          # 'local' | 'bright' | 'auto' (bright for clear / all, local for dense / unresolved)
    cp_invert=False,         # give Cellpose the inverted image (lumens bright)
    cp_device='auto',        # 'auto' (GPU if Cellpose finds one: CUDA or Apple MPS) | 'cpu'
    cp_block=128, cp_halo=24,   # block core and overlap (voxels of the scan); halo >= 2 diameters of the cells in question
    cp_batch=8,              # network tiles per batch (GPU memory)
    cp_cellprob=0.0,         # Cellpose cell-probability threshold (lower = more and larger cells)
    cp_flow_smooth=0.0,      # Cellpose 4: smoothing of the 3D flows (raise to 1-2 if cells come out fragmented)
    cp_min_cover=0.5,        # verdict not_found: the second method covers less than this share of the cell
    cp_max_blocks=0,         # > 0: trial run on this many blocks (those with most candidate voxels)
)


def log(work, msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    with open(os.path.join(work, 'log.txt'), 'a') as f:
        f.write(line + '\n')


def load_cfg(work):
    """Configuration written by s00, with defaults filled in for any key it does not contain."""
    with open(os.path.join(work, 'config_used.json')) as f:
        user = json.load(f)
    cfg = dict(PIPELINE_DEFAULTS); seg = dict(DEFAULTS); seg.update(user.pop('seg', {})); cfg.update(user); cfg['seg'] = seg
    return cfg


def load_manifest(work):
    with open(os.path.join(work, 'manifest.json')) as f:
        return json.load(f)


def save_manifest(work, m):
    tmp = os.path.join(work, 'manifest.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(m, f, indent=1)
    os.replace(tmp, os.path.join(work, 'manifest.json'))


def total_ram_gb():
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2 ** 30
    except (ValueError, OSError, AttributeError):
        return 64.0


def n_workers(cfg, bytes_per_voxel=0, block_voxels=0):
    """One worker per core (or cfg['workers']), capped so that workers x estimated block memory fits in RAM."""
    n = int(cfg['workers']) if int(cfg.get('workers', 0)) > 0 else (os.cpu_count() or 1)
    if bytes_per_voxel and block_voxels:
        per = bytes_per_voxel * block_voxels / 2 ** 30
        n = max(1, min(n, int(cfg.get('ram_fraction', 0.75) * total_ram_gb() / per)))
    return n


def open_raw(path, work=None):
    """Memory-map the input stack (uncompressed TIFF). Compressed TIFFs are converted once to <work>/raw.npy."""
    import tifffile
    try:
        return tifffile.memmap(path, mode='r')
    except Exception:
        dst = os.path.join(work or '.', 'raw.npy')
        if not os.path.exists(dst):
            np.save(dst, tifffile.imread(path))
        return np.load(dst, mmap_mode='r')


def parse_crop(crop, shape):
    if not crop:
        return tuple(slice(0, s) for s in shape)
    out = []
    for r, s in zip(crop.split(','), shape):
        a, b = r.split(':'); a = int(a) if a else 0; b = int(b) if b else s
        out.append(slice(max(a, 0), min(b, s)))
    return tuple(out)


def crop_region(cfg, full_shape):
    """The region of the working box in which cells are kept (turned crop box, or the original box of a run with
    crop_margin), or None. Returns (axis a, inside, rng): `inside` is a bool image over the two other axes of the
    CROPPED stack, the outline filled; rng = (from, to) along axis a in the cropped stack, or None for all of it."""
    reg = cfg.get('crop_region')
    if not reg:
        return None
    from skimage.draw import polygon2mask
    a = int(reg['axis']); rc = [t for t in range(3) if t != a]; sl = parse_crop(cfg['crop'], full_shape)
    poly = np.asarray(reg['polygon'], float) - [sl[rc[0]].start, sl[rc[1]].start]
    inside = polygon2mask((sl[rc[0]].stop - sl[rc[0]].start, sl[rc[1]].stop - sl[rc[1]].start), poly)
    rng = None
    if reg.get('range'):
        rng = (int(reg['range'][0]) - sl[a].start, int(reg['range'][1]) - sl[a].start)
    return a, inside, rng


def region_in_block(reg, sl):
    """Does the block `sl` (slices in the cropped stack) hold any part of the turned box?"""
    a, inside, rng = reg; rc = [t for t in range(3) if t != a]
    if rng is not None and (sl[a].stop <= rng[0] or sl[a].start >= rng[1]):
        return False
    return bool(inside[sl[rc[0]], sl[rc[1]]].any())


def region_at(reg, pts):
    """For points (n, 3) in voxels of the cropped stack: inside the turned box?"""
    a, inside, rng = reg; rc = [t for t in range(3) if t != a]
    pts = np.asarray(pts).reshape(-1, 3).astype(np.int64)
    ok = inside[np.clip(pts[:, rc[0]], 0, inside.shape[0] - 1), np.clip(pts[:, rc[1]], 0, inside.shape[1] - 1)]
    if rng is not None:
        ok = ok & (pts[:, a] >= rng[0]) & (pts[:, a] < rng[1])
    return ok


def raw_view(work):
    """Returns (memmap view of the cropped stack, manifest, cfg)."""
    m = load_manifest(work); cfg = load_cfg(work)
    raw = open_raw(m['input'], work)
    return raw[parse_crop(cfg['crop'], raw.shape)], m, cfg


def to_z(block_u8, m):
    return (np.asarray(block_u8, dtype=np.float32) - np.float32(m['bg_mean'])) / np.float32(m['noise_sigma'])


def iter_blocks(shape, core, halo):
    """Yields (index, core slices, extended slices) covering the volume with non-overlapping cores."""
    k = 0
    for z0 in range(0, shape[0], core):
        for y0 in range(0, shape[1], core):
            for x0 in range(0, shape[2], core):
                c = tuple(slice(a, min(a + core, s)) for a, s in zip((z0, y0, x0), shape))
                e = tuple(slice(max(sl.start - halo, 0), min(sl.stop + halo, s)) for sl, s in zip(c, shape))
                yield k, c, e
                k += 1


def sample_coarse(arr, ext, f):
    """Nearest-neighbour read of a map stored at 1/f resolution, for the full-resolution region `ext`."""
    idx = [np.minimum(np.arange(s.start, s.stop) // f, n - 1) for s, n in zip(ext, arr.shape)]
    return np.asarray(arr[idx[0][0]:idx[0][-1] + 1, idx[1][0]:idx[1][-1] + 1, idx[2][0]:idx[2][-1] + 1])[
        np.ix_(idx[0] - idx[0][0], idx[1] - idx[1][0], idx[2] - idx[2][0])]


def maxpool2(a):
    """2x max-pooling (keeps 1-2 voxel walls); odd sizes are padded by repeating the last plane."""
    pad = [(0, s % 2) for s in a.shape]
    if any(p[1] for p in pad):
        a = np.pad(a, pad, mode='edge')
    z, y, x = a.shape
    return a.reshape(z // 2, 2, y // 2, 2, x // 2, 2).max(axis=(1, 3, 5))


# =============================================================================================
# sample tube (circle model, linear in z) and neck-rule splitting of touching organs
# =============================================================================================
def _fit_circle(pts):
    A = np.c_[2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))]; b = (pts ** 2).sum(1)
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    return c[0], c[1], np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 0))


def _ransac_circle(pts, rmin, tol=2.0, iters=400, seed=0):
    rng = np.random.default_rng(seed); best = (0, None)
    for _ in range(iters):
        cy, cx, r = _fit_circle(pts[rng.choice(len(pts), 3, replace=False)])
        if not np.isfinite(r) or r < rmin or r > 20 * rmin:
            continue
        n = int((np.abs(np.hypot(pts[:, 0] - cy, pts[:, 1] - cx) - r) < tol).sum())
        if n > best[0]:
            best = (n, (cy, cx, r))
    if best[1] is None:
        return None
    cy, cx, r = best[1]
    inl = np.abs(np.hypot(pts[:, 0] - cy, pts[:, 1] - cx) - r) < tol
    cy, cx, r = _fit_circle(pts[inl])
    return cy, cx, r, int(inl.sum())


def fit_tube(tissue2, depth2_native, cfg, n_bands=8):
    """tissue2: bool at 1/2 resolution; depth2_native: distance to the surface in native voxels (1/2-res grid).
    Returns None (no tube in the field of view) or dict(cy, cx, r) = linear models in z, 1/2-res units.
    A fit is accepted only if (a) in every band the thin, z-persistent structure covers >= tube_cover of the
    fitted circle inside the image over >= 300 pixels, and (b) the circle is consistent along z."""
    Z = tissue2.shape[0]; fits = []
    yy, xx = np.indices(tissue2.shape[1:])
    for b in range(n_bands):
        z0, z1 = b * Z // n_bands, (b + 1) * Z // n_bands
        P = (tissue2[z0:z1] & (depth2_native[z0:z1] < cfg['tube_thin'])).mean(0)
        pts = np.argwhere(P > cfg['tube_persist']).astype(float)
        if len(pts) < 300:
            continue
        f = _ransac_circle(pts, cfg['tube_min_radius_frac'] * min(tissue2.shape[1:]), seed=b)
        if f is None:
            continue
        on = np.abs(np.hypot(yy - f[0], xx - f[1]) - f[2]) < 1.5
        if on.sum() >= 300 and P[on].mean() >= cfg.get('tube_cover', 0.6):
            fits.append(((z0 + z1) / 2.0,) + f[:3] + (float(P[on].mean()),))
    if len(fits) < max(3, n_bands // 2):
        return None
    f = np.array(fits); model = {}
    for name, col in (('cy', 1), ('cx', 2), ('r', 3)):
        coef = np.polyfit(f[:, 0], f[:, col], 1)
        if np.abs(np.polyval(coef, f[:, 0]) - f[:, col]).max() > 4.0:      # not one straight tube
            return None
        model[name] = coef.tolist()
    model.update(n_bands=len(fits), coverage=np.round(f[:, 4], 3).tolist())
    return model


def tube_outside_mask_slice(tube, z2, shape_yx2, margin_native):
    """True where the 1/2-res slice z2 lies on or outside the tube wall (minus margin)."""
    cy = np.polyval(tube['cy'], z2); cx = np.polyval(tube['cx'], z2); r = np.polyval(tube['r'], z2) - margin_native / 2.0
    yy, xx = np.ogrid[:shape_yx2[0], :shape_yx2[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 >= r * r


def split_by_neck(d, mask, tau, min_radius, min_distance=4):
    """Label `mask` into parts: cores = maxima of the (smoothed) distance map d with radius >= min_radius;
    touching parts stay together if the neck between them is >= tau x the smaller core radius.
    Returns uint16 ids, 1 = largest."""
    pk = peak_local_max(d, min_distance=min_distance, threshold_abs=min_radius, exclude_border=False)
    out = np.zeros(d.shape, np.uint16)
    if len(pk):
        mk = np.zeros(d.shape, np.int32); mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
        bas = watershed(-d, mk, mask=mask)
        K = len(pk) + 1; peak = np.zeros(K, np.float32); peak[1:] = d[tuple(pk.T)]
        a_, b_, cnt, neck = interface_reduce(bas, d, 'max_of_min')
        uf = UF(K)
        for i in np.argsort(-neck):
            ra, rb = uf.find(a_[i]), uf.find(b_[i])
            if ra != rb and neck[i] >= tau * min(peak[ra], peak[rb]):
                uf.p[rb] = ra; peak[ra] = max(peak[ra], peak[rb])
        root = uf.roots(); root[0] = 0
        v = np.bincount(root[bas].ravel(), minlength=K); v[0] = 0
        order = np.argsort(-v); rank = np.zeros(K, np.int64); rank[order] = np.arange(1, K + 1)
        ids = np.where(v[root] > 0, rank[root], 0); ids[0] = 0
        out = ids[bas].astype(np.uint16)
    rest, nr = ndi.label(mask & (out == 0))          # tissue not reached by any core: own ids after the organs
    if nr:
        out[rest > 0] = (rest[rest > 0] + int(out.max())).astype(np.uint16)
    return out, len(pk)


# =============================================================================================
# cross-band wall test against phase-randomised surrogates (scan-level evidence, used by s05_qc.py)
# =============================================================================================
def _surrogate(c, seed):
    rng = np.random.default_rng(seed)
    ph = np.angle(np.fft.fftn(rng.standard_normal(c.shape)))
    return np.fft.ifftn(np.abs(np.fft.fftn(c - c.mean())) * np.exp(1j * ph)).real.astype(np.float32)


def _xband_one(c, low, thr, marg):
    F = np.fft.fftn(c - c.mean())
    L = np.fft.ifftn(F * low).real.astype(np.float32); H = np.fft.ifftn(F * ~low).real.astype(np.float32)
    dg = ndi.gaussian_filter(L, 3.5) - ndi.gaussian_filter(L, 1.5)
    pk = peak_local_max(dg, min_distance=3, threshold_abs=thr, exclude_border=False)
    mk = np.zeros(c.shape, np.int32); mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    lab = watershed(L, mk)
    inside = ndi.minimum_filter(lab, 3) == ndi.maximum_filter(lab, 3)
    core = np.zeros(c.shape, bool); core[marg:-marg, marg:-marg, marg:-marg] = True
    b = ~inside & core; i = inside & core
    return len(pk), float(H[b].mean() - H[i].mean()), float(L[b].mean() - L[i].mean())


def crossband(c, dog_noise, cut_period=6.0, marg=6, n_surr=24):
    """Labels from periods > cut_period only; boundary-minus-interior contrast measured in the disjoint band of
    shorter periods. For texture without resolved walls the two bands are independent (expected contrast 0).
    Returns dict with the real values and the z-score against phase-randomised surrogates of the same cube."""
    n = c.shape[0]; f = np.fft.fftfreq(n)
    low = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2) < 1.0 / cut_period
    real = _xband_one(c, low, dog_noise, marg)
    sur = np.array([_xband_one(_surrogate(c, s), low, dog_noise, marg) for s in range(n_surr)])
    return dict(seeds=real[0], seeds_surr=float(sur[:, 0].mean()), high_contrast=real[1], low_contrast=real[2],
                low_contrast_surr=float(sur[:, 2].mean()), z_wall=float((real[1] - sur[:, 1].mean()) / sur[:, 1].std(ddof=1)))


def read_cells(work, measured_only=True):
    """cells.csv with flag columns as booleans; optionally only cells that have measurements."""
    import pandas as pd
    t = pd.read_csv(os.path.join(work, 'cells.csv'), low_memory=False)
    if measured_only:
        t = t[t.volume_vox.notna()].copy()
    for c in ('edge_cut', 'measure_halo_cut', 'surface_cell', 'halo_cut', 'has_lumen', 'near_surface', 'oversize', 'dark_cell', 'region_rim'):
        if c in t:
            t[c] = t[c].map(lambda v: str(v).strip().lower() == 'true')
    return t


def bright_reference(z, organ, sigma=16.0, lumen_sigma=1.0):
    """Local bright reference of the tissue: local mean + one local standard deviation of the smoothed intensity,
    computed from tissue voxels only. About the wall / dense-matrix level, in dense and in vacuolated tissue alike."""
    zs = ndi.gaussian_filter(z, lumen_sigma) * organ
    w = np.maximum(ndi.gaussian_filter(organ.astype(np.float32), sigma), 1e-3)
    mu = ndi.gaussian_filter(zs, sigma) / w
    var = np.clip(ndi.gaussian_filter(zs * zs, sigma) / w - mu * mu, 0, None)
    return (mu + np.sqrt(var)).astype(np.float32)


# =============================================================================================
# peeling of the outer layers
# =============================================================================================
PEEL_MODES = ('none', 'layers', 'depth', 'erode')
PEEL_CLASSES = ('all', 'objects_only', 'unresolved')


def peel_tag(mode, n, air, pclass='all', max_tier=0, nodark=False):
    """Short name of a peel setting, used in folder and file names (e.g. 'layers2_air')."""
    if mode in (None, 'none'):
        return 'nodark' if nodark else ''
    return (f'{mode}{float(n):g}' + ('_air' if air else '') + ('' if pclass in (None, 'all') else '_' + pclass)
            + (f'_tier{int(max_tier)}' if max_tier else '') + ('_nodark' if nodark else ''))


def peel_keep(t, mode, n, air, pclass='all', max_tier=0):
    """True for the cells of table t (cells.csv) that remain after peeling at export.
    layers: cells of layer 1..n are removed (layer 0 = not a cell, -1 = not connected to any surface: kept).
    depth : cells whose centroid is closer than n voxels to the surface are removed.
    The *_air columns count enclosed air spaces as outside. 'erode' and 'none' remove nothing here.
    pclass restricts the removal to cells lying on low-confidence tissue (column wall_class_beneath[_air]):
    'objects_only', or 'unresolved' = objects_only + transition. max_tier > 0 restricts it further to cells whose
    evidence tier is <= max_tier."""
    if mode == 'layers':
        lay = t['layer_air' if air else 'layer'].values
        rem = (lay >= 1) & (lay <= n)
    elif mode == 'depth':
        rem = t['depth_air' if air else 'depth'].values < n
    else:
        return np.ones(len(t), bool)
    if pclass not in (None, 'all'):
        cb = t['wall_class_beneath_air' if air else 'wall_class_beneath'].values
        rem &= (cb == 'objects_only') if pclass == 'objects_only' else (cb != 'walls_resolved')
    if max_tier:
        rem &= t['evidence_tier'].values <= max_tier
    return ~rem


def write_air_maps(work, shape, air_labels, n_cells, threads=1):
    """air2.npy (uint8, 1/2 res): voxels of enclosed air spaces = the objects flagged oversize.
    depth_air2.npy (float16, 1/2 res): distance in native voxels to the nearest voxel that is outside the tissue
    or inside an air space. Returns the number of half-resolution air voxels."""
    tissue = np.load(os.path.join(work, 'tissue2.npy')) > 0
    air = np.zeros(tissue.shape, bool)
    if len(air_labels):
        labels = np.load(os.path.join(work, 'labels.npy'), mmap_mode='r')
        lut = np.zeros(int(n_cells) + 1, bool); lut[np.asarray(air_labels, np.int64)] = True
        step = 32
        for z0 in range(0, shape[0], step):
            blk = lut[np.asarray(labels[z0:z0 + step])]
            if blk.any():
                p = maxpool2(blk)
                air[z0 // 2:z0 // 2 + p.shape[0], :p.shape[1], :p.shape[2]] = p[:, :air.shape[1], :air.shape[2]]
    np.save(os.path.join(work, 'air2.npy'), air.astype(np.uint8))
    depth_air = edt(tissue & ~air, threads) * 2.0
    np.save(os.path.join(work, 'depth_air2.npy'), depth_air.astype(np.float16))
    pr = os.path.join(work, 'resp4.npy')          # wall response read from beneath the surface, air spaces counted as surface
    if os.path.exists(pr):
        cfg = load_cfg(work)
        np.save(os.path.join(work, 'resp_in_air4.npy'), interior_response(
            np.load(pr), depth_air[::2, ::2, ::2], np.load(os.path.join(work, 'organ4.npy')), cfg['peel_class_depth']))
    return int(air.sum())


def cell_layers(n_cells, edges, surface, air, excluded, air_as_outside, min_contact=5):
    """Cell-layer number for every label 0..n_cells.
    1 = the cell touches the outside, 2 = it touches a layer-1 cell, and so on (graph distance over cell contacts).
    edges: (m, 3) = label a, label b, shared voxel faces; surface, air, excluded: bool arrays indexed by label.
    Two cells are neighbours if they share at least min_contact faces. `air` objects are never cells; with
    air_as_outside every cell touching one (any contact, as for the outer surface) is layer 1 too.
    Returns int32: 0 = not a cell (label 0, air, excluded), -1 = not connected to any surface cell."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    out = excluded | air; out[0] = True
    ea = edges[:, 0].astype(np.int64); eb = edges[:, 1].astype(np.int64)
    src = surface & ~out
    if air_as_outside:
        touch = np.zeros(n_cells + 1, bool); touch[ea[air[eb]]] = True; touch[eb[air[ea]]] = True
        src |= touch & ~out
    keep = ~out[ea] & ~out[eb] & (edges[:, 2] >= min_contact)
    N = n_cells + 2; s = N - 1; si = np.flatnonzero(src)
    rows = np.r_[ea[keep], si]; cols = np.r_[eb[keep], np.full(len(si), s)]
    G = coo_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(N, N)).tocsr()
    d = dijkstra(G, directed=False, indices=s, unweighted=True)[:n_cells + 1]
    layer = np.where(np.isfinite(d), d, -1).astype(np.int32); layer[out] = 0
    return layer


def interior_response(resp4, depth4, organ4, d0):
    """Wall-contrast response as seen from beneath the surface (all arrays at 1/4 resolution; depth in native voxels).
    The tissue/air edge is itself a strong contrast and raises the response of the outermost cells (measured: surface
    cells on objects-only tissue lie about 0.17 above the tissue beneath them). Therefore, for tissue closer than d0
    voxels to the surface, the value of the nearest point at depth >= d0 is used, provided that point belongs to the
    same organ and is not farther than 2 x d0; elsewhere (thin tissue without an interior) the own value is kept."""
    s = tuple(min(a, b, c) for a, b, c in zip(resp4.shape, depth4.shape, organ4.shape))
    sl = tuple(slice(0, n) for n in s)
    out = np.array(resp4, np.float32, copy=True); r = out[sl]; o = np.asarray(organ4[sl]); d = np.asarray(depth4[sl], np.float32)
    interior = (o > 0) & (d >= d0)
    if interior.any():
        dist, idx = ndi.distance_transform_edt(~interior, return_indices=True)
        src = r[tuple(idx)]
        use = (o > 0) & ~interior & (o[tuple(idx)] == o) & (dist * 4.0 <= 2.0 * d0)
        r[use] = src[use]
    return out


def low_class_mask(resp, pclass, thresholds):
    """True where the (interior) wall response falls in the classes selected by pclass."""
    if pclass == 'objects_only':
        return resp < thresholds[0]
    if pclass == 'unresolved':
        return resp <= thresholds[1]
    return np.ones(np.shape(resp), bool)


def refine_tissue_mask(sm, tissue, dark_t, frac, width, window, trim=0.0):
    """Tighter tissue mask (all arrays at 1/2 resolution; sm = smoothed 2x max-pooled intensity in noise units).
    The first mask calls a voxel dark below dark_t, which is only about one noise sigma above the max-pooled
    background, so the blurred halo of the tissue and narrow gaps between organs stay inside the mask.
    Here a voxel of the mask is dark if sm < max(dark_t, frac x local bright level), the local bright level being the
    local mean + 1 s.d. of sm over the tissue (Gaussian window `window` voxels). The outside advances into such dark
    space only through channels at least `width` voxels wide (morphological opening), so that the lumen of a surface
    cell is not flooded through a thin or broken wall. In addition, dark voxels are removed up to `trim` voxels deep
    from the outside regardless of width (the blur halo around the tissue is a thin dark sheet, not a channel); the
    depth limit bounds what a breach in an outer wall can cost. Returns (new mask, number of 1/2-res voxels removed)."""
    g = window / 2.0
    w = np.maximum(ndi.gaussian_filter(tissue.astype(np.float32), g), 1e-3)
    smt = (sm * tissue).astype(np.float32)
    mu = ndi.gaussian_filter(smt, g) / w
    sd = np.sqrt(np.clip(ndi.gaussian_filter(smt * smt, g) / w - mu * mu, 0, None)); del smt, w
    dark = (sm < np.maximum(dark_t, frac * (mu + sd))) & tissue; del mu, sd
    k = max(int(round(width / 2.0)), 1); st = np.ones((k, k, k), bool)
    ch = ndi.binary_opening(dark, st) if k > 1 else dark
    lab, nl = ndi.label(ch)
    ids = np.unique(lab[ndi.binary_dilation(~tissue) & ch]); ids = ids[ids > 0]
    lut = np.zeros(nl + 1, bool); lut[ids] = True
    inv = lut[lab]; del lab
    if k > 1:                                   # give back the dark voxels the opening shaved off beside the invaded space
        inv = (ndi.binary_dilation(inv, st) & dark) | inv
    kt = int(round(trim / 2.0))
    if kt > 0:                                  # geodesic growth of the outside into dark voxels, kt steps of 2 voxels
        out = ~tissue | inv
        inv = ndi.binary_dilation(out, iterations=kt, mask=dark | out) & tissue
    return tissue & ~inv, int(inv.sum())
