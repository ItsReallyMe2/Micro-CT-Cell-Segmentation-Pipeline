#!/usr/bin/env python
"""
s02b_validate.py - optional second opinion: every cell of the chosen tissue is scored against a second segmentation.

Nothing is replaced: labels.npy stays as s02 wrote it. The second segmentation is made here by Cellpose, or comes
from any other tool as a label volume (--labels FILE: .npy or .tif, same shape as the processed volume, one integer
per cell, 0 = no cell).

  where   unresolved  cells whose wall class is objects_only or transition       <- default
          dense       objects_only only
          all         every cell (oversize objects = air spaces are never tested)

Verdict per tested cell (column val_agreement in cells.csv), checked in this order:
  not_found   cells of the second method cover less than half of it
  merged      one cell of the second method holds most of it and most of another pipeline cell
  split       two or more cells of the second method lie inside it, each at least a fifth of it
  match       one cell of the second method overlaps it with IoU >= 0.5
  partial     none of these
  not_tested  outside the chosen tissue, or outside the blocks of a trial run
Also written: val_iou (best overlap), val_cover (share covered by the second method), val_n_cells (its cells inside).
Agreement is supporting evidence, not proof: both methods read the same image.

Cellpose (when --labels is not given) runs in 3D on blocks (core + halo) that contain cells to test, one block at a
time, so memory does not grow with the scan. Each block is enlarged `scale` times before Cellpose and the masks are
sampled back, so small cells reach the size Cellpose works at (scale 2 = 8 x the voxels of scale 1). Outside the
tissue the image is zero; `norm local` stretches the local texture to the full range, `norm bright` scales to the
local bright level. A block keeps the Cellpose cells whose centre lies in its core.

After scoring, cells.csv is updated in place and, if clean-up packages exist, they are written again so that their
review lists name the cells the second method disagrees with (packages that hold corrections are left untouched).

Usage:  python s02b_validate.py --work WORKDIR [--where unresolved|dense|all] [--labels FILE [--name NAME]]
                                [--scale 1|2|3] [--model NAME] [--norm local|bright] [--invert] [--cpu]
                                [--max-blocks N] [--estimate] [--no-update]
        --estimate    print how much there is to compute and stop
        --max-blocks  trial run on the N blocks with most cells to test
        --no-update   do not touch cells.csv and the clean-up packages (run_all.sh uses this; its later stages do it)
Writes: cells_seg.csv (val_ columns), labels_validation.npy (the second segmentation), qc/validation.csv, qc/validation.png
"""
import argparse, os, sys, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import ndimage as ndi
import mseg

WHERE = ('unresolved', 'dense', 'all')
VAL_COLS = ('val_agreement', 'val_iou', 'val_cover', 'val_n_cells')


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
            raise SystemExit('Cellpose is not installed in this environment: build the environment from environment.yml (see README, "Validation")')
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


def boundary_contrast(L, img, region):
    """Mean brightness of outline voxels minus that of interior voxels, inside `region`."""
    b = np.zeros(L.shape, bool)
    for ax in range(3):
        s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[ax] = slice(0, -1); s1[ax] = slice(1, None); s0, s1 = tuple(s0), tuple(s1)
        d = (L[s0] != L[s1]) & (L[s0] > 0) & (L[s1] > 0); b[s0] |= d; b[s1] |= d
    cell = region & (L > 0); nb = int((cell & b).sum()); ni = int((cell & ~b).sum())
    return (float(img[cell & b].mean() - img[cell & ~b].mean()), nb) if nb > 500 and ni > 500 else (np.nan, nb)


def compare(work, tasks, replaced_old, first_cp, n_show=3, n_score=8, old_name='labels.npy', new_name='labels_validation.npy', tag='validation',
            title='cells of the second method'):
    """Pipeline cells against the cells of the second method in the tested tissue of the blocks with most of it: outline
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
        for name, L in (('pipeline', Lo), ('second method', Ln)):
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
            for j, (title, L, col) in enumerate((('image', None, None), ('pipeline cells', Lo, (1, .85, 0)), (title, Ln, None))):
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
def open_labels(path):
    """A label volume from another tool, without loading it where possible."""
    if path.lower().endswith('.npy'):
        return np.load(path, mmap_mode='r')
    import tifffile
    try:
        return tifffile.memmap(path, mode='r')
    except Exception:
        return tifffile.imread(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', required=True); ap.add_argument('--where', choices=WHERE)
    ap.add_argument('--labels', help='label volume of another tool to validate against (instead of running Cellpose)'); ap.add_argument('--name')
    ap.add_argument('--scale', type=int, choices=(1, 2, 3)); ap.add_argument('--model'); ap.add_argument('--norm', choices=('local', 'bright'))
    ap.add_argument('--invert', action='store_true', default=None); ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--max-blocks', type=int); ap.add_argument('--estimate', action='store_true'); ap.add_argument('--no-update', action='store_true')
    a = ap.parse_args()
    work = a.work; raw, m, cfg = mseg.raw_view(work); shape = raw.shape; seg = cfg['seg']
    for key, val in (('validate', a.where), ('cp_scale', a.scale), ('cp_model', a.model), ('cp_norm', a.norm), ('cp_invert', a.invert),
                     ('cp_device', 'cpu' if a.cpu else None), ('cp_max_blocks', a.max_blocks)):
        if val is not None:
            cfg[key] = val
    where = cfg['validate'] if cfg['validate'] in WHERE else 'unresolved'
    scale = int(cfg['cp_scale']); norm = cfg['cp_norm'] if cfg['cp_norm'] in ('local', 'bright') else ('bright' if where == 'all' else 'local')
    P = lambda name: os.path.join(work, name)
    back = [P(n_.replace('.', '_classical.')) for n_ in ('labels.npy', 'cells_seg.csv', 'cell_rep.npy')]
    if all(os.path.exists(b_) for b_ in back):          # left by the earlier replace mode of this stage: put the pipeline's own cells back
        for b_, n_ in zip(back, ('labels.npy', 'cells_seg.csv', 'cell_rep.npy')):
            os.replace(b_, P(n_))
        m.pop('cellpose', None); m['n_cells'] = int(len(pd.read_csv(P('cells_seg.csv')))); mseg.save_manifest(work, m)
        mseg.log(work, f"s02b validate: this folder held cells replaced by Cellpose (an earlier version of this stage); the pipeline's own "
                       f"{m['n_cells']} cells are restored. Run s03_measure.py, s04_export.py and s05_qc.py to bring tables and stacks in line")
    if not os.path.exists(P('labels.npy')):
        raise SystemExit(f'labels.npy not found in {work}: run s02_segment.py first')
    old = np.load(P('labels.npy'), mmap_mode='r'); t0 = pd.read_csv(P('cells_seg.csv')); rep0 = np.load(P('cell_rep.npy'))
    n0 = len(t0); assert int(t0.label.max()) == n0 and len(rep0) == n0 + 1, 'cells_seg.csv does not match cell_rep.npy'

    # ---- cells to test: by the wall class at the representative point, as s03 assigns the class of a cell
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
    mseg.log(work, f"s02b validate: where = {where}: {int(cand.sum())} of {n0} cells to test ({cand_vox} voxels, "
                   f"{100 * cand_vox / max(float(t0.volume_seg.sum()), 1):.0f} % of all cell voxels) in {total} blocks (core {core}, halo {halo})")
    if not tasks:
        mseg.log(work, '  nothing to do: no cells of the chosen tissue'); return
    t_start = time.time()
    if a.labels:
        # ---- second segmentation from another tool
        ext = open_labels(a.labels); method = a.name or os.path.basename(a.labels)
        if tuple(ext.shape) != tuple(shape):
            raise SystemExit(f'{a.labels} has shape {tuple(ext.shape)}; the processed volume has {tuple(shape)} (z, y, x). With --crop, the labels must cover the same box')
        if a.estimate:
            mseg.log(work, f'  labels of "{method}" fit the volume; nothing to compute but the comparison'); return
        V = np.lib.format.open_memmap(P('labels_validation.npy'), mode='w+', dtype=np.uint32, shape=shape); nv2 = 0
        for z0 in range(0, shape[0], 32):
            blk = np.asarray(ext[z0:z0 + 32]); V[z0:z0 + 32] = blk; nv2 = max(nv2, int(blk.max()))
        V.flush(); info = dict(method=method, source=os.path.abspath(a.labels))
        mseg.log(work, f'  second method: labels from {a.labels} ("{method}"), highest label {nv2}')
    else:
        # ---- second segmentation by Cellpose, block by block; a block keeps the cells whose centre lies in its core
        if int(cfg['cp_max_blocks']) > 0:
            tasks = tasks[:int(cfg['cp_max_blocks'])]
        ext_vox = sum(int(np.prod([s.stop - s.start for s in e])) for _, _, e, _ in tasks) * scale ** 3
        tiles = sum(sum(np.prod([-(-(s.stop - s.start) * scale // 230) for i, s in enumerate(e) if i != ax]) * (e[ax].stop - e[ax].start) * scale
                        for ax in range(3)) for _, _, e, _ in tasks)
        mseg.log(work, f'  Cellpose to compute: {len(tasks)} blocks' + (f' (trial: those with most cells to test, of {total})' if len(tasks) < total else '')
                       + f', {ext_vox / 1e6:.0f} million voxels at scale {scale}, about {tiles} network tiles of 256 x 256 '
                         f'(three viewing directions); image: norm {norm}{", inverted" if cfg["cp_invert"] else ""}')
        if a.estimate:
            return
        runner = make_runner(cfg); method = f'Cellpose {runner.version}'
        mseg.log(work, f'  second method: {method}, model {runner.name}, device {runner.device}')
        tissue2 = np.load(P('tissue2.npy'), mmap_mode='r'); bright4 = np.load(P('bright4.npy'), mmap_mode='r')
        V = np.lib.format.open_memmap(P('labels_validation.npy'), mode='w+', dtype=np.uint32, shape=shape); nv2 = 0
        for i, (k, c, e, nv) in enumerate(tasks):
            t1 = time.time()
            tissue = mseg.sample_coarse(tissue2, e, 2) > 0; inside = cand[np.asarray(old[e])]
            x = prepare(mseg.to_z(raw[e], m), tissue, mseg.sample_coarse(bright4, e, 4), cfg, norm)
            mk, prob = run_block(runner, x, scale); del x, prob
            if mk.shape != inside.shape:
                raise SystemExit(f'Cellpose returned shape {mk.shape} for a block of shape {inside.shape}')
            mk[~inside] = 0                              # compared only where there are cells to test
            vol = np.bincount(mk.ravel()); keep = np.flatnonzero(vol >= seg['min_cell']); keep = keep[keep > 0]
            lut = np.zeros(len(vol), np.int32); lut[keep] = np.arange(1, len(keep) + 1); mk = lut[mk]; n = len(keep)
            if n:
                rp = rep_points(mk, n) + [s.start for s in e]
                own = np.all((rp >= [s.start for s in c]) & (rp < [s.stop for s in c]), axis=1); own[0] = False
                ids = np.flatnonzero(own); lut = np.zeros(n + 1, np.uint32); lut[ids] = np.arange(1, len(ids) + 1); out = lut[mk]
                tgt = V[e]; put = (out > 0) & (tgt == 0)                  # first come, in fixed block order
                tgt[put] = out[put] + np.uint32(nv2); nv2 += len(ids)
            el = time.time() - t_start
            mseg.log(work, f'  block {i + 1}/{len(tasks)}: {time.time() - t1:.0f} s, Cellpose cells so far {nv2}; '
                           f'about {el / (i + 1) * (len(tasks) - i - 1) / 60:.0f} min left')
        V.flush()
        info = dict(method=method, model=runner.name, device=runner.device, scale=scale, norm=norm, invert=bool(cfg['cp_invert']), block=core, halo=halo)

    # ---- score every tested cell against the second segmentation
    vol0 = np.r_[1, np.maximum(t0.volume_seg.values, 1)].astype(float); v2 = np.zeros(nv2 + 1)
    for z0 in range(0, shape[0], 32):
        v2 += np.bincount(np.asarray(V[z0:z0 + 32]).ravel(), minlength=nv2 + 1)
    in_cores = np.zeros(n0 + 1); keys = [np.zeros(0, np.int64)]; cnts = [np.zeros(0, np.int64)]
    for k, c, e, nv in tasks:
        Lo = np.asarray(old[c]).ravel(); L2 = np.asarray(V[c]).ravel(); mk_ = cand[Lo]
        in_cores += np.bincount(Lo[mk_], minlength=n0 + 1); b_ = mk_ & (L2 > 0)
        u, n_ = np.unique(Lo[b_].astype(np.int64) * (nv2 + 1) + L2[b_], return_counts=True); keys.append(u); cnts.append(n_)
    pr = pd.DataFrame(dict(key=np.concatenate(keys), inter=np.concatenate(cnts))).groupby('key', as_index=False).inter.sum()
    pr['old'] = pr.key // (nv2 + 1); pr['v'] = pr.key % (nv2 + 1); pr['vo'] = vol0[pr.old.values]; pr['vc'] = np.maximum(v2[pr.v.values], 1)
    pr['iou'] = pr.inter / (pr.vo + pr.vc - pr.inter)
    tested = cand & (in_cores / vol0 >= 0.9)                 # trial runs: cells that lie in the computed blocks
    cover = np.zeros(n0 + 1); np.add.at(cover, pr.old.values, pr.inter.values); cover /= vol0
    iou = np.zeros(n0 + 1); np.maximum.at(iou, pr.old.values, pr.iou.values)
    ins = pr[(pr.inter >= 0.5 * pr.vc) & (pr.inter >= np.maximum(seg['min_cell'], 0.2 * pr.vo))]   # cells of the second method lying mostly inside
    n_in = np.bincount(ins.old.values, minlength=n0 + 1)                                           # the cell, each at least a fifth of it
    big = pr[pr.inter >= 0.5 * pr.vo]                        # cells of the second method holding most of a pipeline cell
    merged = np.zeros(n0 + 1, bool)
    if len(big):
        merged[big.old.values[(big.v.map(big.groupby('v').old.nunique()) >= 2).values]] = True
    agree = np.select([~tested, cover < float(cfg['cp_min_cover']), merged, n_in >= 2, iou >= 0.5],
                      ['not_tested', 'not_found', 'merged', 'split', 'match'], 'partial')
    new = dict(val_agreement=agree[1:], val_iou=np.where(tested[1:], iou[1:], np.nan), val_cover=np.where(tested[1:], cover[1:], np.nan),
               val_n_cells=np.where(tested[1:], n_in[1:], np.nan))
    t = t0.drop(columns=[c_ for c_ in VAL_COLS + ('cp_agreement', 'cp_iou', 'cp_cover', 'cp_n_cells') if c_ in t0]).assign(**new)
    t.to_csv(P('cells_seg.csv'), index=False); del V
    cls = np.where(resp < th[0], 'dense', np.where(resp <= th[1], 'transition', 'walls resolved'))
    order = ['match', 'split', 'merged', 'partial', 'not_found']; tt = tested[1:]
    tab = pd.crosstab(pd.Series(cls[tt], name='tissue'), pd.Series(agree[1:][tt], name='agreement')).reindex(columns=order, fill_value=0)
    info.update(where=where, blocks=len(tasks), blocks_with_cells_to_test=total, tested=int(tt.sum()), cells_of_second_method=int((v2[1:] > 0).sum()),
                counts={k_: int(v_) for k_, v_ in tab.sum().items()})
    m['validation'] = info; mseg.save_manifest(work, m)
    mseg.log(work, f'  {int(tt.sum())} of {int(cand.sum())} cells tested against {info["cells_of_second_method"]} cells of the second method'
                   + (f' (the others lie outside the {len(tasks)} trial blocks)' if len(tasks) < total else ''))
    for name, r_ in tab.iterrows():
        n_ = max(int(r_.sum()), 1)
        mseg.log(work, f'    {name}: n {int(r_.sum())} - ' + ', '.join(f'{k_} {100 * r_[k_] / n_:.0f} %' for k_ in order))
    tier = t0.evidence_tier.values[tt]; mt = agree[1:][tt] == 'match'
    mseg.log(work, '    share matched by evidence tier 1 / 2 / 3: ' + ' / '.join(f'{100 * mt[tier == k_].mean():.0f} %' if (tier == k_).any() else '-' for k_ in (1, 2, 3)))
    cmp = compare(work, tasks, tested, 1, title=f'cells of the second method ({method})')
    for _, r in (cmp[cmp.block.astype(str) == 'all scored'] if len(cmp) else cmp).iterrows():
        mseg.log(work, f'    outline minus interior brightness, {r["method"]}: {r.outline_minus_interior_grey:.2f} grey levels '
                       f'(same labels shifted by 4 voxels: {r.same_labels_shifted:.2f})')
    mseg.log(work, f'  {(time.time() - t_start) / 60:.1f} min; labels unchanged; wrote val_agreement, val_iou, val_cover, val_n_cells to cells_seg.csv, '
                   'labels_validation.npy, qc/validation.png, qc/validation.csv')
    if a.no_update:
        return
    # ---- bring cells.csv and the clean-up packages in line (labels did not change, so nothing has to be measured again)
    if os.path.exists(P('cells.csv')):
        c = pd.read_csv(P('cells.csv'), low_memory=False)
        c = c.drop(columns=[c_ for c_ in VAL_COLS + ('cp_agreement', 'cp_iou', 'cp_cover', 'cp_n_cells') if c_ in c]).merge(t[['label'] + list(VAL_COLS)], on='label', how='left')
        c.to_csv(P('cells.csv'), index=False); mseg.log(work, '  cells.csv updated')
        if os.path.isdir(P('proofread')):
            subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 's07_proofread.py'), 'export-all', '--work', work], check=False)
            import mregion                          # packages that hold corrections were left as they are: they get the second
            done = []                               # segmentation and the new review list too, their corrections stay
            for d in sorted(os.listdir(P('proofread'))):
                if os.path.exists(os.path.join(P('proofread'), d, 'meta.json')) and mregion.ensure_validation(os.path.join(P('proofread'), d), work)[0]:
                    done.append(d)
            mseg.log(work, f'  second segmentation and review lists in the clean-up packages: {", ".join(done) if done else "none"}')
    else:
        mseg.log(work, '  cells.csv not found: run s03_measure.py to carry the verdicts into the cell table')


if __name__ == '__main__':
    main()
