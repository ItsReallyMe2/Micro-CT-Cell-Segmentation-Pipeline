#!/usr/bin/env python
"""
s02b_cellpose.py - optional: Cellpose cells in place of the classical ones, in the tissue you choose.

Runs after s02_segment.py. The classical cells stay everywhere except where Cellpose is asked to take over AND finds
cells; which method made a cell is recorded per cell (column `method` in cells.csv).

  where   dense       cells whose wall class is objects_only (walls not resolved)          <- the intended use
          unresolved  objects_only and transition
          all         every cell (oversize objects = air spaces always stay classical)

How it works
  1. Candidates: classical cells whose class (wall response at the cell's representative point) is selected by `where`.
  2. Cellpose runs in 3D on blocks (core + halo) that contain candidate voxels. Scan size: only those blocks are
     computed, one at a time, so memory does not grow with the scan. Cell size: each block is enlarged `scale` times
     (linear interpolation) before Cellpose and the masks are sampled back, so small cells reach the size Cellpose
     works at. scale 2 = 8 x the voxels of scale 1.
  3. Image given to Cellpose: outside the tissue it is zero. `norm local` (default for dense / unresolved): intensity
     minus the local tissue mean, divided by 3 local standard deviations, so the weak texture of dense tissue uses
     the full range. `norm bright` (default for all): intensity relative to the local bright level of the tissue.
  4. Stitching: a block keeps the Cellpose cells whose centre lies in its core; cells are clipped to candidate voxels.
  5. Decision per classical cell: it is replaced only if Cellpose cells cover at least `min_cover` of it. Otherwise it
     stays (Cellpose found nothing there). Voxels of replaced cells that Cellpose left empty go to the nearest
     Cellpose cell, so the tissue stays tiled.
  6. Evidence: the same weakest-wall measure (persistence) and tiers as for classical cells. The tier thresholds were
     calibrated on watershed cells, whose outlines follow ridges by construction, so for Cellpose cells they are
     conservative.

The classical result is kept as labels_classical.npy, cells_seg_classical.csv, cell_rep_classical.npy; running this
stage again starts from those files. Afterwards run s03_measure.py, s04_export.py, s05_qc.py (run_all.sh does).

Usage:  python s02b_cellpose.py --work WORKDIR [--where dense|unresolved|all] [--scale 1|2|3] [--model NAME]
                                [--validate] [--norm local|bright] [--invert] [--cpu] [--max-blocks N] [--estimate] [--undo]
        --estimate    print how much there is to compute and stop
        --undo        put the classical result back
        --validate    keep the classical cells; score each one against the Cellpose cells (cp_agreement) instead of replacing
        --max-blocks  trial run on the N blocks with most candidate voxels (the rest stays classical)
Writes: labels.npy, cells_seg.csv, cell_rep.npy (replaced), qc/cellpose_compare.csv, qc/cellpose_compare.png
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
from skimage.segmentation import expand_labels
import mseg

WHERE = ('dense', 'unresolved', 'all')


# ---------------------------------------------------------------------------------------------------------------
# Cellpose
# ---------------------------------------------------------------------------------------------------------------
class Runner:
    """Cellpose 3D on one block. Works with Cellpose 4 (model cpsam) and Cellpose 3 (for example cyto3)."""

    def __init__(self, cfg):
        try:
            import cellpose
            from cellpose import models
        except ImportError:
            raise SystemExit('Cellpose is not installed in this environment: build it from environment.yml of this branch (see README, "Cellpose")')
        self.version = str(cellpose.version); self.major = int(self.version.split('.')[0])
        gpu = cfg['cp_device'] != 'cpu'; name = cfg['cp_model']
        if self.major >= 4:
            self.model = models.CellposeModel(gpu=gpu, **(dict(pretrained_model=name) if name else {}))
        else:
            self.model = models.CellposeModel(gpu=gpu, model_type=name or 'cyto3')
        self.name = name or ('package default (cpsam)' if self.major >= 4 else 'cyto3')
        self.device = str(getattr(self.model, 'device', 'unknown'))
        self.kw = dict(do_3D=True, z_axis=0, channel_axis=None, normalize=False, batch_size=int(cfg['cp_batch']),
                       cellprob_threshold=float(cfg['cp_cellprob']), min_size=0)
        if self.major >= 4:
            self.kw.update(diameter=None, flow3D_smooth=float(cfg['cp_flow_smooth']))     # None: no rescaling inside Cellpose
        else:
            self.kw.update(diameter=30.0, channels=[0, 0])                                # 30 = the models' own size: no rescaling

    def __call__(self, x):
        """x: float32 (Z, Y, X) in 0..1. Returns (masks int32, cell probability float32) of the same shape."""
        masks, flows, _ = self.model.eval(x, **self.kw)
        prob = np.asarray(flows[2], np.float32)
        return np.asarray(masks).astype(np.int32), (prob if prob.shape == masks.shape else np.zeros(masks.shape, np.float32))


def make_runner(cfg):                      # separate, so that tests can put another segmenter in its place
    return Runner(cfg)


def prepare(z, tissue, bright, cfg, norm):
    """Block in noise units -> image in 0..1 for Cellpose (0 outside the tissue)."""
    if norm == 'local':
        flat = mseg.flatten(z, tissue, cfg['seg']['flatten_sigma']); s = float(cfg['bright_window'])
        w = np.maximum(ndi.gaussian_filter(tissue.astype(np.float32), s), 1e-3)
        sd = np.sqrt(np.maximum(ndi.gaussian_filter(flat * flat, s) / w, 1e-6))
        x = np.clip(flat / (3.0 * sd), -1, 1) * 0.5 + 0.5
    else:
        x = np.clip(z / np.maximum(bright, 1e-3), 0, 1.25) / 1.25
    if cfg['cp_invert']:
        x = 1.0 - x
    return np.where(tissue, x, 0).astype(np.float32)


def run_block(runner, x, scale):
    """Enlarge, segment, sample back to the voxels of the scan."""
    if scale > 1:                              # grid_mode: voxel i of the scan = voxels i*scale .. i*scale+scale-1 of the enlarged block
        x = np.clip(ndi.zoom(x, scale, order=1, grid_mode=True, mode='nearest'), 0, 1)
    masks, prob = runner(x)
    if scale > 1:
        o = scale // 2; masks = masks[o::scale, o::scale, o::scale]; prob = prob[o::scale, o::scale, o::scale]
    return np.ascontiguousarray(masks), np.ascontiguousarray(prob)


def rep_points(lab, n):
    """One voxel inside every label 1..n: the centre of mass, or the cell's voxel nearest to it."""
    idx = np.arange(1, n + 1)
    com = np.rint(np.array(ndi.center_of_mass(lab > 0, lab, idx))).astype(np.int64).reshape(-1, 3)
    com = np.minimum(np.maximum(com, 0), np.array(lab.shape) - 1)
    rep = np.zeros((n + 1, 3), np.int64); rep[1:] = com
    bad = np.flatnonzero(lab[tuple(com.T)] != idx) + 1
    obj = ndi.find_objects(lab, max_label=n)
    for k in bad:
        sl = obj[k - 1]
        if sl is None:
            continue
        p = np.argwhere(lab[sl] == k) + [s.start for s in sl]
        rep[k] = p[np.argmin(((p - rep[k]) ** 2).sum(1))]
    return rep


def not_volume_faces(shape_e, e, shape):
    """Faces of an extended block that are not faces of the volume (a cell touching them was cut by the halo)."""
    face = np.zeros(shape_e, bool)
    for ax in range(3):
        sl = [slice(None)] * 3
        if e[ax].start > 0:
            sl[ax] = 0; face[tuple(sl)] = True
        sl = [slice(None)] * 3
        if e[ax].stop < shape[ax]:
            sl[ax] = -1; face[tuple(sl)] = True
    return face


# ---------------------------------------------------------------------------------------------------------------
# evidence of the new cells (same measure as s02) and comparison with the classical cells
# ---------------------------------------------------------------------------------------------------------------
def _evidence(args):
    work, k, c, e, first_cp = args
    raw, m, cfg = mseg.raw_view(work); seg = cfg['seg']
    L = np.asarray(np.load(os.path.join(work, 'labels.npy'), mmap_mode='r')[e])
    if not (L >= first_cp).any():
        return None
    tissue = mseg.sample_coarse(np.load(os.path.join(work, 'tissue2.npy'), mmap_mode='r'), e, 2) > 0
    height = ndi.gaussian_filter(mseg.flatten(mseg.to_z(raw[e], m), tissue, seg['flatten_sigma']), seg['height_sigma'])
    uniq, inv = np.unique(L, return_inverse=True); loc = inv.reshape(L.shape).astype(np.int32)
    if uniq[0] != 0:                           # no background in this block: keep 0 free
        loc += 1; uniq = np.r_[0, uniq]
    n = len(uniq)
    a, b, cnt, passh = mseg.interface_reduce(loc, height, 'min_of_max'); ok = cnt >= seg['min_contact']
    low = np.full(n, np.inf, np.float32); np.minimum.at(low, a[ok], passh[ok]); np.minimum.at(low, b[ok], passh[ok])
    depth = np.asarray(ndi.minimum(height, loc, index=np.arange(n)), np.float32)
    pers = np.where(np.isfinite(low), low - depth, np.nan)
    surf = np.zeros(n, bool); surf[np.unique(loc[ndi.binary_dilation(~tissue) & (loc > 0)])] = True
    cut = np.zeros(n, bool); cut[np.unique(loc[not_volume_faces(L.shape, e, raw.shape)])] = True
    rep = np.load(os.path.join(work, 'cell_rep.npy'), mmap_mode='r')
    ids = uniq[uniq >= first_cp]; r = np.asarray(rep[ids])
    own = np.all((r >= [s.start for s in c]) & (r < [s.stop for s in c]), axis=1)
    j = np.searchsorted(uniq, ids[own])
    if len(j) == 0:
        return None
    sub = np.zeros(n, np.int32); sub[j] = np.arange(1, len(j) + 1)      # a point inside the cell as it is after stitching and filling
    rp = rep_points(sub[loc], len(j))[1:] + [s.start for s in e]
    return pd.DataFrame(dict(label=ids[own], persistence=pers[j], surface_cell=surf[j], halo_cut=cut[j], rz=rp[:, 0], ry=rp[:, 1], rx=rp[:, 2]))


def boundary_contrast(L, img, region):
    """Mean brightness of outline voxels minus that of interior voxels, inside `region`."""
    b = np.zeros(L.shape, bool)
    for ax in range(3):
        s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[ax] = slice(0, -1); s1[ax] = slice(1, None); s0, s1 = tuple(s0), tuple(s1)
        d = (L[s0] != L[s1]) & (L[s0] > 0) & (L[s1] > 0); b[s0] |= d; b[s1] |= d
    cell = region & (L > 0); nb = int((cell & b).sum()); ni = int((cell & ~b).sum())
    return (float(img[cell & b].mean() - img[cell & ~b].mean()), nb) if nb > 500 and ni > 500 else (np.nan, nb)


def compare(work, tasks, replaced_old, first_cp, n_show=3, n_score=8, old_name='labels_classical.npy', new_name='labels.npy', tag='cellpose_compare',
            title='Cellpose cells (cyan) and remaining classical cells (yellow)'):
    """Classical against Cellpose cells in the replaced tissue of the blocks with most of it: counts, sizes, outline
    contrast with a shifted-label control, and a picture."""
    raw, m, cfg = mseg.raw_view(work)
    old = np.load(os.path.join(work, old_name), mmap_mode='r'); new = np.load(os.path.join(work, new_name), mmap_mode='r')
    rows = []; pics = []
    for k, c, e, nvox in tasks[:n_score]:
        Lo = np.asarray(old[c]); Ln = np.asarray(new[c]); reg = replaced_old[Lo] & (Ln >= first_cp)
        if reg.sum() < 5000:
            continue
        img = np.asarray(raw[c], np.float32); sh = (4, 4, 4)
        inner = np.zeros(reg.shape, bool); inner[8:-8, 8:-8, 8:-8] = True; reg &= inner     # rolled labels wrap at the faces
        for name, L in (('classical', Lo), ('cellpose', Ln)):
            real, nb = boundary_contrast(L, img, reg); ctrl, _ = boundary_contrast(np.roll(L, sh, (0, 1, 2)), img, reg)
            vol = np.bincount(L[reg]); vol = vol[vol > 0]
            rows.append(dict(block=k, method=name, region_voxels=int(reg.sum()), cells_touching=len(vol),
                             outline_minus_interior_grey=real, same_labels_shifted=ctrl, outline_voxels=nb))
        if len(pics) < n_show:
            z = int(np.argmax(reg.sum(axis=(1, 2)))); pics.append((k, z + c[0].start, img[z], Lo[z], Ln[z], reg[z]))
    os.makedirs(os.path.join(work, 'qc'), exist_ok=True)
    t = pd.DataFrame(rows)
    if len(t):
        tot = []
        for name, g in t.groupby('method'):
            wt = g.outline_voxels.clip(lower=1)
            tot.append(dict(block='all scored', method=name, region_voxels=int(g.region_voxels.sum()), outline_voxels=int(g.outline_voxels.sum()),
                            outline_minus_interior_grey=np.average(g.outline_minus_interior_grey.fillna(0), weights=wt),
                            same_labels_shifted=np.average(g.same_labels_shifted.fillna(0), weights=wt)))
        t = pd.concat([t, pd.DataFrame(tot)], ignore_index=True)
    t.to_csv(os.path.join(work, 'qc', tag + '.csv'), index=False)
    if pics:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        from skimage.segmentation import find_boundaries
        fig, ax = plt.subplots(len(pics), 3, figsize=(15, 5 * len(pics)), squeeze=False)
        for i, (k, z, im, Lo, Ln, reg) in enumerate(pics):
            lo, hi = np.percentile(im, [1, 99.5])
            for j, (title, L, col) in enumerate((('image', None, None), ('classical cells', Lo, (1, .85, 0)), (title, Ln, None))):
                ax[i, j].imshow(im, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest'); ax[i, j].set_axis_off()
                ax[i, j].set_title(f'{title} - block {k}, slice z = {z}' if j == 0 else title, fontsize=10)
                if L is None:
                    continue
                bd = find_boundaries(L, mode='inner'); o = np.zeros(L.shape + (4,), np.float32)
                if col is None:
                    o[bd & (L >= first_cp)] = (0, .9, 1, 1); o[bd & (L < first_cp)] = (1, .85, 0, 1)
                else:
                    o[bd] = col + (1,)
                ax[i, j].imshow(o, interpolation='nearest')
        fig.tight_layout(); fig.savefig(os.path.join(work, 'qc', tag + '.png'), dpi=110); plt.close(fig)
    return t


# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', required=True); ap.add_argument('--where', choices=WHERE)
    ap.add_argument('--scale', type=int, choices=(1, 2, 3)); ap.add_argument('--model'); ap.add_argument('--norm', choices=('local', 'bright'))
    ap.add_argument('--invert', action='store_true', default=None); ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--max-blocks', type=int); ap.add_argument('--estimate', action='store_true'); ap.add_argument('--undo', action='store_true')
    ap.add_argument('--validate', action='store_true', default=None)
    a = ap.parse_args()
    work = a.work; raw, m, cfg = mseg.raw_view(work); shape = raw.shape; seg = cfg['seg']
    if a.undo:                                  # back to the classical result
        names = ('labels.npy', 'cells_seg.csv', 'cell_rep.npy')
        if not all(os.path.exists(os.path.join(work, n_.replace('.', '_classical.'))) for n_ in names):
            raise SystemExit('nothing to undo: no classical result is stored in this work folder')
        for n_ in names:
            os.replace(os.path.join(work, n_.replace('.', '_classical.')), os.path.join(work, n_))
        m['n_cells'] = int(len(pd.read_csv(os.path.join(work, 'cells_seg.csv')))); m.pop('cellpose', None); mseg.save_manifest(work, m)
        mseg.log(work, f"s02b cellpose --undo: classical result restored ({m['n_cells']} cells); now run s03_measure.py, s04_export.py and s05_qc.py")
        return
    for key, val in (('cellpose', a.where), ('cp_scale', a.scale), ('cp_model', a.model), ('cp_norm', a.norm), ('cp_invert', a.invert),
                     ('cp_device', 'cpu' if a.cpu else None), ('cp_max_blocks', a.max_blocks), ('cp_mode', 'validate' if a.validate else None)):
        if val is not None:
            cfg[key] = val
    validate = cfg['cp_mode'] == 'validate'
    where = cfg['cellpose'] if cfg['cellpose'] in WHERE else 'dense'
    scale = int(cfg['cp_scale']); norm = cfg['cp_norm'] if cfg['cp_norm'] in ('local', 'bright') else ('bright' if where == 'all' else 'local')
    P = lambda name: os.path.join(work, name)
    # ---- the classical result is the starting point, also when this stage is run again
    if validate and os.path.exists(P('labels_classical.npy')):
        raise SystemExit('this work folder holds a result in which Cellpose cells replaced classical ones; validation scores the classical cells, '
                         'so run  s02b_cellpose.py --work ... --undo  first')
    for name in ('labels.npy', 'cells_seg.csv', 'cell_rep.npy'):
        back = P(name.replace('.', '_classical.'))
        if not os.path.exists(back):
            if not os.path.exists(P(name)):
                raise SystemExit(f'{name} not found in {work}: run s02_segment.py first')
            if a.estimate or validate:
                continue
            os.replace(P(name), back)
    src = lambda name: P(name.replace('.', '_classical.')) if os.path.exists(P(name.replace('.', '_classical.'))) else P(name)
    old = np.load(src('labels.npy'), mmap_mode='r'); t0 = pd.read_csv(src('cells_seg.csv')); rep0 = np.load(src('cell_rep.npy'))
    n0 = len(t0); assert int(t0.label.max()) == n0 and len(rep0) == n0 + 1, 'cells_seg.csv does not match cell_rep.npy'

    # ---- 1. candidates: by the wall class at the representative point, as s03 assigns the class of a cell
    resp4 = np.load(P('resp4.npy'), mmap_mode='r'); q = np.minimum(rep0[1:] // 4, np.array(resp4.shape) - 1)
    resp = np.asarray(resp4)[q[:, 0], q[:, 1], q[:, 2]]; th = cfg['class_thresholds']
    sel = np.ones(n0, bool) if where == 'all' else (resp < th[0] if where == 'dense' else resp <= th[1])
    cand = np.zeros(n0 + 1, bool); cand[1:] = sel & ~t0.oversize.values.astype(bool)
    core, halo = int(cfg['cp_block']), int(cfg['cp_halo'])
    tasks = []
    for k, c, e in mseg.iter_blocks(shape, core, halo):
        nv = int(cand[np.asarray(old[c])].sum())
        if nv:
            tasks.append((k, c, e, nv))
    tasks.sort(key=lambda s: -s[3]); total = len(tasks); cand_vox = sum(s[3] for s in tasks)
    if int(cfg['cp_max_blocks']) > 0:
        tasks = tasks[:int(cfg['cp_max_blocks'])]
    ext_vox = sum(int(np.prod([s.stop - s.start for s in e])) for _, _, e, _ in tasks) * scale ** 3
    tiles = sum(sum(np.prod([-(-(s.stop - s.start) * scale // 230) for i, s in enumerate(e) if i != ax]) * (e[ax].stop - e[ax].start) * scale
                    for ax in range(3)) for _, _, e, _ in tasks)
    mseg.log(work, f"s02b cellpose{' (validation: the classical cells stay)' if validate else ''}: where = {where}: {int(cand.sum())} of {n0} classical cells are candidates ({cand_vox} voxels, "
                   f"{100 * cand_vox / max(float(t0.volume_seg.sum()), 1):.0f} % of all cell voxels) in {total} blocks (core {core}, halo {halo})"
                   + (f'; trial on the {len(tasks)} blocks with most candidate voxels' if len(tasks) < total else ''))
    mseg.log(work, f'  to compute: {len(tasks)} blocks, {ext_vox / 1e6:.0f} million voxels at scale {scale}, about {tiles} network tiles of 256 x 256 '
                   f'(three viewing directions); image: norm {norm}{", inverted" if cfg["cp_invert"] else ""}')
    if a.estimate or not tasks:
        if not tasks:
            mseg.log(work, '  nothing to do: no candidate cells')
            for name in ('labels.npy', 'cells_seg.csv', 'cell_rep.npy'):      # put the classical result back in place
                if not os.path.exists(P(name)):
                    os.replace(P(name.replace('.', '_classical.')), P(name))
        return

    # ---- 2.-4. Cellpose block by block; cells are kept by the block whose core holds their centre
    runner = make_runner(cfg)
    mseg.log(work, f'  Cellpose {runner.version}, model {runner.name}, device {runner.device}')
    tissue2 = np.load(P('tissue2.npy'), mmap_mode='r'); bright4 = np.load(P('bright4.npy'), mmap_mode='r')
    cp = np.lib.format.open_memmap(P('cp_tmp.npy'), mode='w+', dtype=np.uint32, shape=shape)
    off = 0; parts = []; t_start = time.time()
    for i, (k, c, e, nv) in enumerate(tasks):
        t1 = time.time()
        tissue = mseg.sample_coarse(tissue2, e, 2) > 0; inside = cand[np.asarray(old[e])]
        x = prepare(mseg.to_z(raw[e], m), tissue, mseg.sample_coarse(bright4, e, 4), cfg, norm)
        mk, prob = run_block(runner, x, scale); del x
        if mk.shape != inside.shape:
            raise SystemExit(f'Cellpose returned shape {mk.shape} for a block of shape {inside.shape}')
        mk[~inside] = 0                                  # cells exist only where classical cells are to be replaced
        vol = np.bincount(mk.ravel()); keep = np.flatnonzero(vol >= seg['min_cell']); keep = keep[keep > 0]
        lut = np.zeros(len(vol), np.int32); lut[keep] = np.arange(1, len(keep) + 1); mk = lut[mk]; n = len(keep)
        if n:
            rp = rep_points(mk, n) + [s.start for s in e]
            own = np.all((rp >= [s.start for s in c]) & (rp < [s.stop for s in c]), axis=1); own[0] = False
            ids = np.flatnonzero(own); lut = np.zeros(n + 1, np.uint32); lut[ids] = np.arange(1, len(ids) + 1); out = lut[mk]
            if len(ids):
                idx = np.arange(1, len(ids) + 1); vol = np.bincount(out.ravel(), minlength=len(ids) + 1)[1:]
                cut = np.zeros(len(ids) + 1, bool); cut[np.unique(out[not_volume_faces(out.shape, e, shape)])] = True
                tgt = cp[e]; put = (out > 0) & (tgt == 0)                 # first come, in fixed block order
                written = np.bincount(out[put], minlength=len(ids) + 1)[1:]
                tgt[put] = out[put] + np.uint32(off)
                parts.append(pd.DataFrame(dict(cp=np.arange(off + 1, off + len(ids) + 1), block=k, rep_z=rp[ids, 0], rep_y=rp[ids, 1], rep_x=rp[ids, 2],
                                               cp_prob=np.asarray(ndi.mean(prob, out, idx), np.float32), written_frac=written / np.maximum(vol, 1), vol_written=written,
                                               halo_cut_cp=cut[1:])))
                off += len(ids)
        dt = time.time() - t1; el = time.time() - t_start
        mseg.log(work, f'  block {i + 1}/{len(tasks)}: {dt:.0f} s, Cellpose cells so far {off}; '
                       f'about {el / (i + 1) * (len(tasks) - i - 1) / 60:.0f} min left')
    cp.flush()
    ncp = sum(len(p_) for p_ in parts)
    if validate:
        # ---- validation: nothing is replaced. Every tested classical cell is scored against the Cellpose cells.
        vol0 = np.r_[1, np.maximum(t0.volume_seg.values, 1)].astype(float)
        vcp = np.r_[0, np.concatenate([p_.vol_written.values for p_ in parts])].astype(float) if parts else np.zeros(1)
        in_cores = np.zeros(n0 + 1); keys = []; cnts = []
        for k, c, e, nv in tasks:
            Lo = np.asarray(old[c]).ravel(); Lc = np.asarray(cp[c]).ravel(); mk_ = cand[Lo]
            in_cores += np.bincount(Lo[mk_], minlength=n0 + 1); b_ = mk_ & (Lc > 0)
            u, n_ = np.unique(Lo[b_].astype(np.int64) * (ncp + 1) + Lc[b_], return_counts=True); keys.append(u); cnts.append(n_)
        pr = pd.DataFrame(dict(key=np.concatenate(keys), inter=np.concatenate(cnts))).groupby('key', as_index=False).inter.sum()
        pr['old'] = pr.key // (ncp + 1); pr['cp'] = pr.key % (ncp + 1); pr['vo'] = vol0[pr.old.values]; pr['vc'] = np.maximum(vcp[pr.cp.values], 1)
        pr['iou'] = pr.inter / (pr.vo + pr.vc - pr.inter)
        tested = cand & (in_cores / vol0 >= 0.9)                 # trial runs: cells that lie in the computed blocks
        cover = np.zeros(n0 + 1); np.add.at(cover, pr.old.values, pr.inter.values); cover /= vol0
        iou = np.zeros(n0 + 1); np.maximum.at(iou, pr.old.values, pr.iou.values)
        ins = pr[(pr.inter >= 0.5 * pr.vc) & (pr.inter >= np.maximum(seg['min_cell'], 0.2 * pr.vo))]   # Cellpose cells lying mostly inside the
                                                                 # classical cell, each at least a fifth of it
        n_in = np.bincount(ins.old.values, minlength=n0 + 1)
        big = pr[pr.inter >= 0.5 * pr.vo]                        # Cellpose cells holding most of a classical cell
        shared = big.cp.map(big.groupby('cp').old.nunique()) >= 2 if len(big) else pd.Series([], dtype=bool)
        merged = np.zeros(n0 + 1, bool); merged[big.old.values[shared.values]] = True
        agree = np.select([~tested, cover < float(cfg['cp_min_cover']), merged, n_in >= 2, iou >= 0.5],
                          ['not_tested', 'not_found', 'merged', 'split', 'match'], 'partial')
        t = t0.drop(columns=[c_ for c_ in ('cp_agreement', 'cp_iou', 'cp_cover', 'cp_n_cells') if c_ in t0]).copy()
        t['cp_agreement'] = agree[1:]; t['cp_iou'] = np.where(tested[1:], iou[1:], np.nan); t['cp_cover'] = np.where(tested[1:], cover[1:], np.nan)
        t['cp_n_cells'] = np.where(tested[1:], n_in[1:], np.nan)
        t.to_csv(P('cells_seg.csv'), index=False)
        cp.flush(); del cp; os.replace(P('cp_tmp.npy'), P('labels_cellpose.npy'))
        cls = np.where(resp < th[0], 'dense', np.where(resp <= th[1], 'transition', 'walls resolved'))
        order = ['match', 'split', 'merged', 'partial', 'not_found']; tt = tested[1:]
        tab = pd.crosstab(pd.Series(cls[tt], name='tissue'), pd.Series(agree[1:][tt], name='agreement')).reindex(columns=order, fill_value=0)
        m['cellpose_validation'] = dict(where=where, scale=scale, norm=norm, invert=bool(cfg['cp_invert']), model=runner.name, version=runner.version,
                                        device=runner.device, blocks=len(tasks), blocks_with_candidates=total, tested=int(tt.sum()), cellpose_cells=int(ncp),
                                        counts={k_: int(v_) for k_, v_ in tab.sum().items()})
        mseg.save_manifest(work, m)
        mseg.log(work, f'  validation: {int(tt.sum())} of {int(cand.sum())} candidate classical cells tested against {ncp} Cellpose cells'
                       + (f' (the others lie outside the {len(tasks)} trial blocks)' if len(tasks) < total else ''))
        for name, r_ in tab.iterrows():
            n_ = max(int(r_.sum()), 1)
            mseg.log(work, f'    {name}: n {int(r_.sum())} - ' + ', '.join(f'{k_} {100 * r_[k_] / n_:.0f} %' for k_ in order))
        tier = t0.evidence_tier.values[tt]; mt = agree[1:][tt] == 'match'
        mseg.log(work, '    share matched by evidence tier 1 / 2 / 3: ' + ' / '.join(f'{100 * mt[tier == k_].mean():.0f} %' if (tier == k_).any() else '-' for k_ in (1, 2, 3)))
        mseg.log(work, f'    not_found = Cellpose covers less than {cfg["cp_min_cover"]:g} of the classical cell; merged = one Cellpose cell holds most of it and '
                       'most of another classical cell; split = two or more Cellpose cells lie inside it, each at least a fifth of it; '
                       'match = one Cellpose cell overlaps it with IoU >= 0.5; partial = none of these (checked in this order)')
        compare(work, tasks, tested, 1, old_name='labels.npy', new_name='labels_cellpose.npy', tag='cellpose_validate', title='Cellpose cells')
        mseg.log(work, f'  total {(time.time() - t_start) / 60:.1f} min; labels unchanged; wrote cp_agreement, cp_iou, cp_cover, cp_n_cells to cells_seg.csv, '
                       'labels_cellpose.npy, qc/cellpose_validate.png and .csv; now run s03_measure.py (then s07_proofread.py export-all for the review lists)')
        return
    if ncp == 0:                                # nothing found: the classical result stays as it is
        del cp; os.remove(P('cp_tmp.npy'))
        for name in ('labels.npy', 'cells_seg.csv', 'cell_rep.npy'):
            os.replace(P(name.replace('.', '_classical.')), P(name))
        m.pop('cellpose', None); m['n_cells'] = n0; mseg.save_manifest(work, m)
        mseg.log(work, f'  Cellpose found no cells in {len(tasks)} blocks: the classical result is kept unchanged')
        return
    tc = pd.concat(parts, ignore_index=True)

    # ---- 5. decision per classical cell, then fill
    covered = np.zeros(n0 + 1); vcp = np.zeros(ncp + 1, np.int64)
    for k, c, e, nv in tasks:
        Lo = np.asarray(old[c]); Lc = np.asarray(cp[c])
        covered += np.bincount(Lo.ravel(), weights=(Lc > 0).ravel(), minlength=n0 + 1)
    vol0 = np.r_[1, np.maximum(t0.volume_seg.values, 1)]
    replaced = cand & (covered / vol0 >= float(cfg['cp_min_cover']))
    for k, c, e, nv in tasks:                             # Cellpose voxels in cells that stay classical are dropped
        Lo = np.asarray(old[c]); tgt = cp[c]; Lc = np.asarray(tgt); Lc[~replaced[Lo]] = 0; tgt[...] = Lc
        vcp += np.bincount(Lc.ravel(), minlength=ncp + 1)
    keepc = vcp >= seg['min_cell']; keepc[0] = False
    lutk = np.where(keepc, np.arange(ncp + 1), 0).astype(np.uint32); far = 0
    for k, c, e, nv in tasks:                             # empty voxels of replaced cells go to the nearest Cellpose cell
        Le = lutk[np.asarray(cp[e])]; free = replaced[np.asarray(old[e])] & (Le == 0)
        if free.any():
            grown = expand_labels(Le, distance=halo); Le[free] = grown[free]
        inner = tuple(slice(a_.start - b_.start, a_.stop - b_.start) for a_, b_ in zip(c, e))
        far += int((replaced[np.asarray(old[c])] & (Le[inner] == 0)).sum())
        cp[c] = Le[inner]
    cp.flush()

    # ---- merge: kept classical cells first (old order), then the Cellpose cells
    stay = np.ones(n0 + 1, bool); stay[0] = False; stay[replaced] = False
    lut_old = np.zeros(n0 + 1, np.uint32); lut_old[stay] = np.arange(1, int(stay.sum()) + 1); first_cp = int(stay.sum()) + 1
    lut_cp = np.zeros(ncp + 1, np.uint32); lut_cp[keepc] = np.arange(first_cp, first_cp + int(keepc.sum()))
    new = np.lib.format.open_memmap(P('labels.npy'), mode='w+', dtype=np.uint32, shape=shape)
    vfin = np.zeros(ncp + 1, np.int64)
    for z0 in range(0, shape[0], 32):
        s = slice(z0, min(z0 + 32, shape[0])); out = lut_old[np.asarray(old[s])]; Lc = np.asarray(cp[s]); mk = Lc > 0
        if mk.any():
            out[mk] = lut_cp[Lc[mk]]; vfin += np.bincount(Lc[mk], minlength=ncp + 1)
        new[s] = out
    new.flush(); del new, cp
    os.remove(P('cp_tmp.npy'))
    tk = t0[stay[1:]].copy(); tk['label'] = lut_old[tk.label.values]; tk['method'] = 'classical'
    tn = tc[keepc[1:]].copy(); tn['label'] = lut_cp[tn.cp.values]; tn['method'] = 'cellpose'
    tn['volume_seg'] = vfin[tn.cp.values]; tn['cp_fill_frac'] = 1.0 - vcp[tn.cp.values] / np.maximum(vfin[tn.cp.values], 1)
    rep = np.zeros((first_cp + len(tn), 3), np.int32); rep[lut_old[1:][stay[1:]]] = rep0[1:][stay[1:]]
    if len(tn):
        rep[tn.label.values] = tn[['rep_z', 'rep_y', 'rep_x']].values
    np.save(P('cell_rep.npy'), rep)

    # ---- 6. evidence of the Cellpose cells, with the measure and the reference distributions of s02
    with ProcessPoolExecutor(mseg.n_workers(cfg, 60, (core + 2 * halo) ** 3)) as ex:
        ev = [r for r in ex.map(_evidence, [(work, k, c, e, first_cp) for k, c, e, nv in tasks]) if r is not None]
    ev = pd.concat(ev, ignore_index=True).drop_duplicates('label') if ev else pd.DataFrame(columns=['label', 'persistence', 'surface_cell', 'halo_cut', 'rz', 'ry', 'rx'])
    tn = tn.merge(ev, on='label', how='left')
    got = tn.rz.notna().values
    tn.loc[got, ['rep_z', 'rep_y', 'rep_x']] = tn.loc[got, ['rz', 'ry', 'rx']].values
    tn[['rep_z', 'rep_y', 'rep_x']] = tn[['rep_z', 'rep_y', 'rep_x']].astype(int)
    if len(tn):
        rep[tn.label.values] = tn[['rep_z', 'rep_y', 'rep_x']].values; np.save(P('cell_rep.npy'), rep)
    tn['halo_cut'] = tn.halo_cut.fillna(False).astype(bool) | tn.halo_cut_cp.values.astype(bool); tn['surface_cell'] = tn.surface_cell.fillna(False).astype(bool)
    npq = np.array(m['null_persistence_q']); pers = tn.persistence.astype(float)
    tn['p_noise'] = np.where(pers.isna(), np.nan, 1.0 - np.interp(pers.fillna(0).values, npq, np.array(m['null_quantiles'])))
    tn['confidence'] = 1.0 - tn.p_noise
    if m.get('texture_null_persistence_q'):
        tn['p_texture'] = np.where(pers.isna(), np.nan, 1.0 - np.interp(pers.fillna(0).values, np.array(m['texture_null_persistence_q']), np.linspace(0, 1, 201)))
    else:
        tn['p_texture'] = np.nan
    tn['evidence_tier'] = np.select([tn.p_texture < 0.01, tn.p_noise < 0.01], [3, 2], 1)
    tn['n_pieces'] = 1; tn['has_lumen'] = False; tn['oversize'] = tn.volume_seg > cfg['max_cell_volume']; tn.loc[tn.oversize, 'evidence_tier'] = 0
    for col in ('seed_snr', 'lumen_frac', 'lumen_radius'):
        tn[col] = np.nan
    tk['cp_prob'] = np.nan; tk['cp_fill_frac'] = np.nan
    cols = list(t0.columns) + ['method', 'cp_prob', 'cp_fill_frac']
    t = pd.concat([tk[[c_ for c_ in cols if c_ in tk]], tn[[c_ for c_ in cols if c_ in tn]]], ignore_index=True).sort_values('label')
    t.to_csv(P('cells_seg.csv'), index=False)
    m['n_cells'] = int(len(t))
    m['cellpose'] = dict(where=where, scale=scale, norm=norm, invert=bool(cfg['cp_invert']), model=runner.name, version=runner.version, device=runner.device,
                         block=core, halo=halo, min_cover=float(cfg['cp_min_cover']), blocks=len(tasks), blocks_with_candidates=total,
                         candidates=int(cand.sum()), classical_replaced=int(replaced.sum()), cellpose_cells=int(len(tn)), first_cellpose_label=first_cp)
    mseg.save_manifest(work, m)
    rp_ = t0[replaced[1:]]
    mseg.log(work, f'  replaced {int(replaced.sum())} of {int(cand.sum())} candidate classical cells by {len(tn)} Cellpose cells '
                   f'({int((cand & ~replaced).sum())} candidates stay classical: {"outside the trial blocks, or " if len(tasks) < total else ""}Cellpose covered less than {cfg["cp_min_cover"]:g} of them); '
                   f'{far} voxels left empty (no Cellpose cell within {halo} voxels)')
    if len(tn) and len(rp_):
        mseg.log(work, f'  median volume: replaced classical {rp_.volume_seg.median():.0f}, Cellpose {tn.volume_seg.median():.0f} voxels; '
                       f'evidence tiers 1/2/3: classical {[int((rp_.evidence_tier == k_).sum()) for k_ in (1, 2, 3)]}, '
                       f'Cellpose {[int((tn.evidence_tier == k_).sum()) for k_ in (1, 2, 3)]}; '
                       f'seam conflicts (written < 90 %) {int((tn.written_frac < 0.9).sum())}; median share of a cell added by filling {tn.cp_fill_frac.median():.2f}')
    cmp = compare(work, tasks, replaced, first_cp)
    w = cmp[cmp.block.astype(str) == 'all scored'] if len(cmp) else cmp
    for _, r in w.iterrows():
        mseg.log(work, f'  outline minus interior brightness, {r["method"]}: {r.outline_minus_interior_grey:.2f} grey levels '
                       f'(same labels shifted by 4 voxels: {r.same_labels_shifted:.2f})')
    mseg.log(work, f'  total {(time.time() - t_start) / 60:.1f} min; wrote qc/cellpose_compare.csv, qc/cellpose_compare.png; '
                   f'now run s03_measure.py, s04_export.py and s05_qc.py')


if __name__ == '__main__':
    main()
