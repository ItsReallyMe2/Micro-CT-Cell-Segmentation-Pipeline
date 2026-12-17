"""
mregion.py - region packages: one organ or box cut out of a finished run into a self-contained folder that can be
copied to another computer, corrected by hand (napari or MorphoGraphX) and analysed (s07_analyze.py).

A package folder holds
  meta.json            where the box sits in the scan, voxel size, calibration, settings
  signal.tif           raw image of the box, 16 bit (grey value x 257), ImageJ TIFF
  labels_auto.tif      automatic cells of the box, 16 bit, numbered 1..n (local numbers)
  maps.npz             tissue mask, wall response, local bright reference, region mask (voxels of the selected organ)
  cells_auto.csv       table of the automatic cells (local_label -> scan-wide label and measurements)
  review_list.csv      cells worth looking at first, with the reason
after manual clean-up:
  labels_corrected.tif corrected cells (written by proofread_napari.py, or saved from MorphoGraphX)
  edits.json           log of the corrections made in napari
  excluded.csv         cells kept in the labels but marked "leave out of the analysis"
"""
import os, json
import numpy as np, pandas as pd
from scipy import ndimage as ndi
import mseg

MAX_LABELS = 65000          # 16-bit label stacks (MorphoGraphX)


def signal16(raw):
    """Image voxels for a 16-bit signal stack: an 8-bit value v is stored as v * 257 (0..255 -> 0..65535), which keeps
    every grey value distinct and is undone exactly by // 257. Other bit depths are refused: the same multiplication
    would wrap their values around."""
    a = np.asarray(raw)
    if a.dtype != np.uint8:
        raise SystemExit(f'signal stacks are written from 8-bit scans only (this scan is {a.dtype}); nothing was written')
    return a.astype(np.uint16) * 257


def write_tif16(path, arr, vs=1.0):
    import tifffile
    tifffile.imwrite(path, np.ascontiguousarray(arr).astype(np.uint16), imagej=True, resolution=(1.0 / vs, 1.0 / vs),
                     metadata=dict(spacing=vs, unit='um', axes='ZYX'))


def validation_names(columns):
    """Names of the validation methods, from the per-method verdict columns val_NAME (see s02b_validate.py)."""
    cols = set(columns)
    return [c[4:] for c in columns if c.startswith('val_') and c + '_iou' in cols and c not in ('val_agreement',)]


def ensure_validation(pkg_dir, work=None):
    """Brings the second segmentations of s02b_validate.py into a package, if the work folder has any: the part of each
    labels_validation_NAME.npy that lies in the package's box (labels_validation_NAME.tif), the verdicts (val_ columns
    of cells_auto.csv) and a review list that names the cells a method disagrees with. Corrections in the package are
    not touched. Returns (list of (name, tif path), message)."""
    import tifffile, glob
    meta = json.load(open(os.path.join(pkg_dir, 'meta.json'))); work = work or meta.get('source_work')
    def have():
        return [(os.path.basename(f)[len('labels_validation_'):-4], f) for f in sorted(glob.glob(os.path.join(pkg_dir, 'labels_validation_*.tif')))]
    pc = os.path.join(pkg_dir, 'cells_auto.csv')
    if not work or not os.path.exists(os.path.join(work, 'cells_seg.csv')) or not os.path.exists(pc):
        return have(), ('second segmentations of the package' if have() else 'no validation found')
    ts = pd.read_csv(os.path.join(work, 'cells_seg.csv')); names = validation_names(ts.columns)
    srcs = {n: os.path.join(work, f'labels_validation_{n}.npy') for n in names}; srcs = {n: f for n, f in srcs.items() if os.path.exists(f)}
    stale = [n for n, f in have() if n not in srcs]
    todo = [n for n, f in srcs.items() if not os.path.exists(os.path.join(pkg_dir, f'labels_validation_{n}.tif'))
            or os.path.getmtime(os.path.join(pkg_dir, f'labels_validation_{n}.tif')) < os.path.getmtime(f)]
    if not todo and not stale:
        return have(), ('second segmentations of the package' if have() else 'no validation found')
    c = pd.read_csv(pc); c = c.drop(columns=[k for k in c.columns if k.startswith('val_')])
    chk = c[~c.box_cut.astype(bool)].merge(ts[['label', 'volume_seg']], on='label', how='left')
    if len(chk) == 0 or (chk.volume_vox == chk.volume_seg).mean() < 0.95:     # the folder was segmented again since this package was made
        return have(), 'the work folder was segmented again since this package was made: export the package again to see the validation'
    box = tuple(slice(int(o), int(o) + int(n)) for o, n in zip(meta['origin_zyx'], meta['shape']))
    for n in stale:
        os.remove(os.path.join(pkg_dir, f'labels_validation_{n}.tif'))
    for n in todo:
        V = np.load(srcs[n], mmap_mode='r'); out = os.path.join(pkg_dir, f'labels_validation_{n}.tif')
        if any(b.stop > s_ for b, s_ in zip(box, V.shape)):
            continue
        try:
            tifffile.imwrite(out, np.ascontiguousarray(V[box]).astype(np.uint32), compression='zlib')
        except Exception:
            tifffile.imwrite(out, np.ascontiguousarray(V[box]).astype(np.uint32))
    c = c.merge(ts[['label'] + [k for k in ts.columns if k.startswith('val_')]], on='label', how='left'); c.to_csv(pc, index=False)
    review_list(c).to_csv(os.path.join(pkg_dir, 'review_list.csv'), index=False)
    return have(), 'second segmentations taken from the work folder'


def read_labels(path):
    import tifffile
    a = tifffile.imread(path)
    if a.ndim != 3:
        raise SystemExit(f'{path}: expected a 3D label stack, got shape {a.shape}')
    return a.astype(np.int32)


class Package:
    """Loads a package folder. labels = corrected stack if present (or `use`), else the automatic one."""
    def __init__(self, folder, use=None):
        import tifffile
        self.dir = folder
        self.meta = json.load(open(os.path.join(folder, 'meta.json')))
        self.signal = tifffile.imread(os.path.join(folder, 'signal.tif'))
        m = np.load(os.path.join(folder, 'maps.npz'))
        self.tissue = m['tissue']; self.region = m['region']
        self.resp = m['resp'].astype(np.float32); self.bright = m['bright'].astype(np.float32)
        corr = os.path.join(folder, 'labels_corrected.tif')
        self.source = use or ('corrected' if os.path.exists(corr) else 'auto')
        self.labels = read_labels(corr if self.source == 'corrected' else os.path.join(folder, 'labels_auto.tif'))
        if self.labels.shape != self.signal.shape:
            raise SystemExit(f'label stack {self.labels.shape} and signal {self.signal.shape} differ in size')
        p = os.path.join(folder, 'excluded.csv')
        # exclusions are made on the corrected labels and their numbers refer to that stack only
        self.excluded = set()
        if os.path.exists(p) and self.source == 'corrected':
            e = pd.read_csv(p)
            if len(e) == 0:                         # saved without any cell left out: only the header line
                pass
            elif {'z', 'y', 'x'} <= set(e.columns):  # found by position, so label numbers may have changed since
                q = e[['z', 'y', 'x']].astype(np.int64).values
                self.excluded = set(int(v) for v in self.labels[q[:, 0], q[:, 1], q[:, 2]]) - {0}
            else:
                self.excluded = set(e.local_label.astype(int))

    def z(self):
        """Signal in noise units."""
        return ((self.signal.astype(np.float32) / 257.0) - np.float32(self.meta['bg_mean'])) / np.float32(self.meta['noise_sigma'])


# =============================================================================================
# measurements on a box (same definitions as s03_measure.py, computed from whatever label stack is given)
# =============================================================================================
def _faces_to(lab, other):
    """Per label: number of voxel faces that touch a voxel where `other` is True."""
    n = int(lab.max()); out = np.zeros(n + 1, np.int64)
    for ax in range(3):
        a = [slice(None)] * 3; b = [slice(None)] * 3
        a[ax] = slice(0, -1); b[ax] = slice(1, None); a = tuple(a); b = tuple(b)
        out += np.bincount(lab[a][other[b]], minlength=n + 1) + np.bincount(lab[b][other[a]], minlength=n + 1)
    out[0] = 0
    return out


def outside_mask(lab, tissue, not_cells, min_hole=200):
    """Free space of a box: everything that is not tissue, objects that are not cells (air spaces, dark cells), and
    holes of at least min_hole voxels without a label inside the tissue (cells deleted by hand)."""
    out = ~tissue | not_cells[lab]
    holes, nh = ndi.label((lab == 0) & tissue)
    if nh:
        big = np.bincount(holes.ravel()) >= min_hole; big[0] = False; out |= big[holes]
    return out


def measure(lab, z, tissue, resp, bright, region, meta, surface_area=True):
    """Per-cell table for a label stack of a box. Lengths in voxels. Returns (table, contacts, depth map).
    'Outside' is defined inside the box itself (see outside_mask), so that organs facing an enclosed air space,
    or a false cell removed by hand, have their surface there; depth and layers are counted from that surface."""
    P = meta['settings']; n = int(lab.max())
    if n == 0:
        return pd.DataFrame(), np.zeros((0, 3), np.int64), np.zeros(lab.shape, np.float32)
    vol = np.bincount(lab.ravel(), minlength=n + 1).astype(np.float64)
    zz, yy, xx = (v.astype(np.int32) for v in np.nonzero(lab)); li = lab[zz, yy, xx]
    co = [np.bincount(li, weights=v, minlength=n + 1) / np.maximum(vol, 1) for v in (zz, yy, xx)]
    d = [zz - co[0][li], yy - co[1][li], xx - co[2][li]]
    cov = np.zeros((n + 1, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = np.bincount(li, weights=d[i] * d[j], minlength=n + 1) / np.maximum(vol, 1)
    del d
    ev, evec = np.linalg.eigh(cov + np.eye(3) * 1e-9)
    axes = 2.0 * np.sqrt(5.0 * np.clip(ev, 0, None)); major = evec[:, :, 2]
    zs = ndi.gaussian_filter(z, P['lumen_sigma'])
    bv = zs[zz, yy, xx] > P['dark_cell_level'] * bright[zz, yy, xx]
    bright_share = np.bincount(li, weights=bv, minlength=n + 1) / np.maximum(vol, 1)
    mean_z = np.bincount(li, weights=zs[zz, yy, xx], minlength=n + 1) / np.maximum(vol, 1)
    wresp = np.bincount(li, weights=resp[zz, yy, xx], minlength=n + 1) / np.maximum(vol, 1)
    in_region = np.bincount(li, weights=region[zz, yy, xx], minlength=n + 1) / np.maximum(vol, 1) > 0.5
    del zs, bv
    a_, b_, cnt, _ = mseg.interface_reduce(lab, np.zeros(lab.shape, np.float32), 'mean_of_max')
    ok = cnt >= P['min_contact']
    nn = np.bincount(np.r_[a_[ok], b_[ok]], minlength=n + 1)
    contact = np.bincount(np.r_[a_, b_], weights=np.r_[cnt, cnt], minlength=n + 1)
    oversize = vol > P['max_cell_volume']
    E = np.c_[a_, b_, cnt].astype(np.int64)
    present = vol > 0; present[0] = False
    dim = (bright_share < P['dark_cell_share']) & present & ~oversize
    out0 = outside_mask(lab, tissue, oversize)
    dark = mseg.cell_layers(n, E, (_faces_to(lab, out0) > 0) & dim, np.zeros(n + 1, bool), ~dim, False, P['min_contact']) > 0
    outside = out0 | dark[lab]; del out0
    depth = mseg.edt(~outside, os.cpu_count() or 1)
    out_faces = _faces_to(lab, outside); out_faces[oversize | dark] = 0
    face = np.zeros(lab.shape, bool)
    for ax in range(3):
        sl = [slice(None)] * 3; sl[ax] = 0; face[tuple(sl)] = True; sl[ax] = -1; face[tuple(sl)] = True
    box_cut = np.zeros(n + 1, bool); box_cut[np.unique(lab[face])] = True; box_cut[0] = False
    ci = [np.clip(np.round(c).astype(int), 0, s - 1) for c, s in zip(co, lab.shape)]
    dep = depth[ci[0], ci[1], ci[2]]
    area = np.full(n + 1, np.nan)
    objs = ndi.find_objects(lab)
    if surface_area:
        from skimage.measure import marching_cubes, mesh_surface_area
        for i, sl in enumerate(objs, 1):
            if sl is None:
                continue
            try:
                v, f, _, _ = marching_cubes(np.pad(lab[sl] == i, 1).astype(np.float32), 0.5)
                area[i] = mesh_surface_area(v, f)
            except Exception:
                pass
    surface = out_faces > 0
    layer = mseg.cell_layers(n, E, surface.copy(), oversize | dark, ~present, False, P['min_contact'])
    t0, t1 = P['class_thresholds']
    ids = np.flatnonzero(present); V = vol[ids]
    t = pd.DataFrame(dict(
        local_label=ids, volume_vox=V.astype(np.int64), eq_diameter=(6 * V / np.pi) ** (1 / 3),
        cz=co[0][ids], cy=co[1][ids], cx=co[2][ids],
        axis_major=axes[ids, 2], axis_mid=axes[ids, 1], axis_minor=axes[ids, 0], elongation=axes[ids, 2] / np.maximum(axes[ids, 0], 1e-6),
        major_dir_z=major[ids, 0], major_dir_y=major[ids, 1], major_dir_x=major[ids, 2],
        surface_area=area[ids], sphericity=np.pi ** (1 / 3) * (6 * V) ** (2 / 3) / area[ids],
        n_neighbours=nn[ids], contact_area_faces=contact[ids], outside_faces=out_faces[ids],
        outside_share=out_faces[ids] / np.maximum(out_faces[ids] + contact[ids], 1),
        depth=dep[ids], layer=layer[ids], surface_cell=surface[ids],
        wall_response=wresp[ids], wall_class=np.select([wresp[ids] < t0, wresp[ids] > t1], ['objects_only', 'walls_resolved'], 'transition'),
        bright_share=bright_share[ids], mean_z=mean_z[ids], dark_cell=dark[ids], oversize=oversize[ids],
        in_region=in_region[ids], box_cut=box_cut[ids]))
    return t, E, depth


def review_list(t):
    """Cells worth checking first, most suspicious first. t: table from measure() (+ evidence_tier if known)."""
    ok = t[~t.oversize & ~t.dark_cell & t.in_region]
    med = ok.groupby('wall_class').volume_vox.median()
    m = t.wall_class.map(med).fillna(ok.volume_vox.median() if len(ok) else 1.0)
    rules = [('dark_cell: mostly dark and open to the outside, probably not tissue', t.dark_cell, 0),
             ('oversize: too large for one cell, probably air or a false merge', t.oversize, 1),
             ('giant: more than 5 x the typical volume of its tissue class', (t.volume_vox > 5 * m) & ~t.oversize, 2),
             ('tiny: less than 0.2 x the typical volume of its tissue class', t.volume_vox < 0.2 * m, 4),
             ('irregular: sphericity below 0.5', t.sphericity < 0.5, 5)]
    if 'val_agreement' in t:                   # second opinions of s02b_validate.py
        names = validation_names(t.columns); bad = t.val_agreement.isin(['split', 'merged', 'not_found'])
        said = pd.Series('', index=t.index)
        for n in names:
            v = t[f'val_{n}'].fillna('not_tested'); said = said + np.where(v.values == 'not_tested', '', n + ' ' + v.values + ', ')
        rules.append(('validation disagrees', bad, 3)); val_said = said.str.rstrip(', ')
    else:
        val_said = None
    if 'evidence_tier' in t:
        rules.append(('tier 1: weakest wall not above noise', t.evidence_tier == 1, 6))
    rows = []
    for reason, mask, pr in rules:
        s = t[mask.fillna(False) & t.in_region]
        if reason == 'validation disagrees':     # name the methods and what each says
            reason = 'validation disagrees: ' + val_said[s.index]
        rows.append(s.assign(reason=reason, priority=pr)[['local_label', 'priority', 'reason', 'cz', 'cy', 'cx', 'volume_vox']])
    r = pd.concat(rows).sort_values(['priority', 'volume_vox'], ascending=[True, False]).drop_duplicates('local_label')
    return r.reset_index(drop=True)


# =============================================================================================
# comparison of the automatic with the corrected labels
# =============================================================================================
def compare(auto, corr, mask=None):
    """How the automatic cells relate to the corrected ones, inside `mask` (default: wherever either has a label).
    Returns (summary dict, per-automatic-cell status array). Status of an automatic cell:
      unchanged  best-matching corrected cell overlaps it with IoU >= 0.9
      over_split it lies (>= 50 %) inside a corrected cell that holds two or more automatic cells -> pieces were merged
      under_split two or more corrected cells lie (>= 50 % each) inside it                          -> it was split
      removed    >= 50 % of its voxels have no label after correction
      reshaped   anything else (boundary moved)"""
    from skimage.metrics import variation_of_information, adapted_rand_error
    if mask is None:
        mask = (auto > 0) | (corr > 0)
    a = auto[mask].astype(np.int64); c = corr[mask].astype(np.int64)
    na = int(a.max()) + 1; nc = int(c.max()) + 1
    key, cnt = np.unique(a * nc + c, return_counts=True); ka = key // nc; kc = key % nc
    va = np.bincount(a, minlength=na).astype(float); vc = np.bincount(c, minlength=nc).astype(float)
    frac_a = cnt / va[ka]                       # share of the automatic cell lying in this corrected cell
    frac_c = cnt / vc[kc]                       # share of the corrected cell lying in this automatic cell
    iou = cnt / (va[ka] + vc[kc] - cnt)
    status = np.full(na, 'reshaped', object)
    best = np.zeros(na); np.maximum.at(best, ka[kc > 0], iou[kc > 0])
    removed = np.zeros(na); removed[ka[kc == 0]] = frac_a[kc == 0]
    home = (frac_a >= 0.5) & (ka > 0) & (kc > 0)                    # automatic cell ka sits inside corrected cell kc
    n_in_c = np.bincount(kc[home], minlength=nc)
    over = np.zeros(na, bool); over[ka[home]] = n_in_c[kc[home]] >= 2
    inside = (frac_c >= 0.5) & (ka > 0) & (kc > 0)                  # corrected cell kc sits inside automatic cell ka
    under = np.bincount(ka[inside], minlength=na) >= 2
    status[over] = 'over_split'; status[under] = 'under_split'
    status[removed >= 0.5] = 'removed'; status[(best >= 0.9) & ~under] = 'unchanged'
    present = va > 0; present[0] = False
    st = pd.Series(status[present]).value_counts()
    both = (a > 0) & (c > 0)
    vi_split, vi_merge = variation_of_information(c[both], a[both])  # H(auto | corrected), H(corrected | auto)
    are, prec, rec = adapted_rand_error(c[both], a[both])
    summ = dict(cells_automatic=int(present.sum()), cells_corrected=int((vc[1:] > 0).sum()),
                **{f'automatic_cells_{k}': int(st.get(k, 0)) for k in ('unchanged', 'over_split', 'under_split', 'removed', 'reshaped')},
                voxels_changed_share=float((a != c).mean()),
                vi_split=float(vi_split), vi_merge=float(vi_merge), adapted_rand_error=float(are), rand_precision=float(prec), rand_recall=float(rec))
    return summ, status


# =============================================================================================
# editing session (used by proofread_napari.py; works without napari, so it can be scripted and tested)
# =============================================================================================
# ---------------------------------------------------------------- display colours for label stacks
def label_palette(n=20):
    """n colours that stay easy to tell apart when laid half-transparent over the grey image, and their distances
    (CIELAB, as seen at 40 % opacity over mid grey). Chosen one by one, each the farthest from those already chosen."""
    import colorsys
    from skimage.color import rgb2lab
    cand = np.array([colorsys.hsv_to_rgb(h / 36, s_, v_) for h in range(36) for s_, v_ in ((1, 1), (0.45, 1), (1, 0.62))], np.float32)
    seen = rgb2lab((0.4 * cand + 0.6 * 0.45)[None])[0]; pick = [0]
    while len(pick) < min(int(n), len(cand)):
        pick.append(int(np.linalg.norm(seen[:, None] - seen[pick][None], axis=2).min(1).argmax()))
    return cand[pick], np.linalg.norm(seen[pick][:, None] - seen[pick][None], axis=2)


def label_pairs(lab, reach=2, slab=64):
    """Pairs (a < b) of labels that lie within `reach` voxels of each other along an axis; computed slab by slab."""
    n = int(lab.max()) + 1; out = []
    for z0 in range(0, lab.shape[0], slab):
        sub = np.asarray(lab[z0:z0 + slab + reach]).astype(np.int64); core = min(slab, lab.shape[0] - z0)
        for ax in range(3):
            for st in range(1, reach + 1):
                a = sub[tuple(slice(0, sub.shape[i] - st) if i == ax else (slice(0, core) if i == 0 else slice(None)) for i in range(3))]
                b = sub[tuple(slice(st, None) if i == ax else (slice(0, core) if i == 0 else slice(None)) for i in range(3))]
                m_ = (a != b) & (a > 0) & (b > 0)
                if m_.any():
                    out.append(np.unique(np.minimum(a[m_], b[m_]) * n + np.maximum(a[m_], b[m_])))
    code = np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)
    return np.stack([code // n, code % n], 1)


def pick_colour(dist, used, count):
    """Index of the palette colour farthest from the colours `used` by the neighbours; among near-equal ones the least used."""
    used = np.asarray(used, int)
    if len(used):
        s_ = dist[:, used].min(1); ok = np.flatnonzero(s_ >= 0.9 * s_.max())
    else:
        ok = np.arange(len(dist))
    return int(ok[np.argmin(np.asarray(count)[ok])])


def neighbour_colours(lab, n_colours=20):
    """A colour for every label such that cells next to each other never share one and differ as much as the palette
    allows, so that two cells are not mistaken for one. Returns (palette index per label, -1 where there is no such
    label; palette RGB; palette distances). The label numbers are not changed: this is for display only."""
    pal, dist = label_palette(n_colours); pairs = label_pairs(lab); n = int(lab.max()) + 1
    nb = [[] for _ in range(n)]
    for a, b in pairs.tolist():
        nb[a].append(b); nb[b].append(a)
    idx = np.full(n, -1, np.int32); count = np.zeros(len(pal), np.int64)
    present = np.flatnonzero(np.bincount(np.asarray(lab).ravel(), minlength=n)); present = present[present > 0]
    for k in sorted(present.tolist(), key=lambda k_: -len(nb[k_])):          # cells with most neighbours first
        used = np.unique(idx[nb[k]]); idx[k] = pick_colour(dist, used[used >= 0], count); count[idx[k]] += 1
    return idx, pal, dist


class EditSession:
    """Corrections on the label stack of a package, each one logged and undoable.
    merge(ids)           all cells of the list become the first one
    delete(ids)          cells are removed (label 0): use for space that is not a cell
    exclude(ids)         cells stay in the labels but are left out of the analysis (toggle)
    split(id, p1, p2)    the cell is divided in two by a watershed grown from the two points (z, y, x) on the image
    undo()               takes back the last correction
    save()               writes labels_corrected.tif, edits.json, excluded.csv"""
    def __init__(self, folder):
        self.pkg = Package(folder)
        self.dir = folder; self.lab = self.pkg.labels; self.signal = self.pkg.signal
        self.vs = float(self.pkg.meta.get('voxel_size_um', 1.0))
        self.excluded = set(self.pkg.excluded)
        p = os.path.join(folder, 'edits.json')
        self.log = json.load(open(p))['edits'] if (os.path.exists(p) and self.pkg.source == 'corrected') else []
        self._undo = []
        self.next_label = int(self.lab.max()) + 1
        self.box = {i: sl for i, sl in enumerate(ndi.find_objects(self.lab), 1) if sl is not None}

    def _union(self, ids):
        sls = [self.box[i] for i in ids if i in self.box]
        return tuple(slice(min(s[k].start for s in sls), max(s[k].stop for s in sls)) for k in range(3))

    def _push(self, sl):
        self._undo.append((sl, self.lab[sl].copy(), set(self.excluded), self.next_label, dict(self.box), len(self.log)))

    def _check(self, ids):
        ids = [int(i) for i in dict.fromkeys(ids) if int(i) > 0]
        missing = [i for i in ids if i not in self.box]
        if missing:
            raise ValueError(f'no such cell: {missing}')
        return ids

    def merge(self, ids):
        ids = self._check(ids)
        if len(ids) < 2:
            raise ValueError('merge needs at least two different cells')
        sl = self._union(ids); self._push(sl)
        sub = self.lab[sl]; sub[np.isin(sub, ids[1:])] = ids[0]
        for i in ids[1:]:
            self.box.pop(i); self.excluded.discard(i)
        self.box[ids[0]] = sl
        self.log.append(dict(op='merge', ids=ids)); return ids[0]

    def delete(self, ids):
        ids = self._check(ids)
        if not ids:
            raise ValueError('nothing selected')
        sl = self._union(ids); self._push(sl)
        sub = self.lab[sl]; sub[np.isin(sub, ids)] = 0
        for i in ids:
            self.box.pop(i); self.excluded.discard(i)
        self.log.append(dict(op='delete', ids=ids))

    def exclude(self, ids):
        ids = self._check(ids)
        self._push(tuple(slice(0, 0) for _ in range(3)))
        for i in ids:
            (self.excluded.discard if i in self.excluded else self.excluded.add)(i)
        self.log.append(dict(op='exclude_toggle', ids=ids))

    def split(self, cell, p1, p2, sigma=1.0, compactness=0.05):
        from skimage.segmentation import watershed
        cell = self._check([cell])[0]
        p1 = tuple(int(round(v)) for v in p1); p2 = tuple(int(round(v)) for v in p2)
        if self.lab[p1] != cell or self.lab[p2] != cell or p1 == p2:
            raise ValueError('split needs two different points inside the same cell')
        sl = self.box[cell]; self._push(sl)
        sub = self.lab[sl]; mask = sub == cell
        off = np.array([s.start for s in sl])
        mk = np.zeros(sub.shape, np.int32); mk[tuple(np.array(p1) - off)] = 1; mk[tuple(np.array(p2) - off)] = 2
        h = ndi.gaussian_filter(self.signal[sl].astype(np.float32), sigma); lo, hi = float(h[mask].min()), float(h[mask].max())
        # brightness (0..1 within the cell) plus a distance term: the cut follows a bright wall between the two points
        # if there is one, and otherwise falls about half-way between them
        parts = watershed((h - lo) / max(hi - lo, 1e-6), mk, mask=mask, compactness=compactness)
        new = self.next_label; self.next_label += 1
        sub[parts == 2] = new
        self.box[new] = sl
        self.log.append(dict(op='split', id=cell, new_id=new, p1=list(p1), p2=list(p2), sigma=sigma, compactness=compactness)); return new

    def rescan(self):
        """Call after voxels were painted by hand outside the logged operations."""
        self.box = {i: sl for i, sl in enumerate(ndi.find_objects(self.lab), 1) if sl is not None}
        self.next_label = int(self.lab.max()) + 1; self._undo = []

    def undo(self):
        if not self._undo:
            return False
        sl, old, exc, nxt, box, nlog = self._undo.pop()
        self.lab[sl] = old; self.excluded = exc; self.next_label = nxt; self.box = box; del self.log[nlog:]
        return True

    def save(self):
        if int(self.lab.max()) > 65535:
            raise ValueError('more than 65535 labels: cannot be written as a 16-bit stack')
        write_tif16(os.path.join(self.dir, 'labels_corrected.tif'), self.lab, self.vs)
        json.dump(dict(edits=self.log), open(os.path.join(self.dir, 'edits.json'), 'w'), indent=1)
        rows = []                                # a voxel inside each excluded cell: stays valid if another program renumbers the labels
        for i in sorted(self.excluded):
            p = np.argwhere(self.lab == i)
            if len(p):
                z, y, x = p[len(p) // 2]; rows.append(dict(local_label=int(i), z=int(z), y=int(y), x=int(x)))
        pd.DataFrame(rows, columns=['local_label', 'z', 'y', 'x']).to_csv(os.path.join(self.dir, 'excluded.csv'), index=False)
        return len(self.log)


# =============================================================================================
# manual organ selection: strokes on a quarter-resolution overview -> organs -> whole cells
# =============================================================================================
def pool_mean4(a):
    pad = [(0, (-s) % 4) for s in a.shape]
    a = np.pad(a, pad, mode='edge').astype(np.float32); z, y, x = a.shape
    return a.reshape(z // 4, 4, y // 4, 4, x // 4, 4).mean(axis=(1, 3, 5))


def grow_organs(strokes4, tissue4, depth4):
    """Every stroke (integer > 0, quarter resolution) expands through the tissue; strokes meet at the narrowest
    connection between them (seeded watershed on the depth map: deep = organ core, shallow = neck).
    Tissue that no stroke can reach stays 0."""
    from skimage.segmentation import watershed
    s = tuple(min(a, b, c) for a, b, c in zip(strokes4.shape, tissue4.shape, depth4.shape)); sl = tuple(slice(0, n) for n in s)
    t = tissue4[sl] > 0
    out = np.zeros(strokes4.shape, np.uint16)
    out[sl] = watershed(-np.asarray(depth4[sl], np.float32), np.where(t, strokes4[sl], 0).astype(np.int32), mask=t)
    return out


def assign_cells(organ4, cell_rep):
    """Organ number of every cell = organ at the cell's representative point: whole cells, never cut."""
    q = np.minimum(np.asarray(cell_rep) // 4, np.array(organ4.shape) - 1)
    ids = organ4[q[:, 0], q[:, 1], q[:, 2]].astype(np.int32); ids[0] = 0
    return ids


def load_strokes(folder, shape):
    s = np.zeros(shape, np.uint16)
    p = os.path.join(folder, 'strokes.npz')
    if os.path.exists(p):
        d = np.load(p); c = d['coords']
        if len(c):
            s[c[:, 0], c[:, 1], c[:, 2]] = d['ids']
    pn = os.path.join(folder, 'names.json')
    names = {int(k): v for k, v in json.load(open(pn)).items()} if os.path.exists(pn) else {}
    return s, names


def save_strokes(folder, strokes4, names):
    c = np.argwhere(strokes4 > 0).astype(np.int16)
    np.savez_compressed(os.path.join(folder, 'strokes.npz'), coords=c, ids=strokes4[strokes4 > 0].astype(np.uint16))
    used = set(np.unique(strokes4).tolist()) - {0}
    json.dump({str(k): names.get(k, f'organ_{k}') for k in sorted(used)}, open(os.path.join(folder, 'names.json'), 'w'), indent=1)
