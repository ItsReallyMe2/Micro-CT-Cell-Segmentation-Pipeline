#!/usr/bin/env python
"""
s03_measure.py - per-cell geometry from the final label volume, in parallel blocks.

Each cell is measured once, in the block whose core holds its representative point, from the stitched labels.
Lengths in voxels (and in micrometres if voxel_size_um is set in the configuration).

Cell layers: `layer` = 1 for cells touching the outside of the tissue, 2 for their inward neighbours, and so on
(graph distance over cell contacts of at least seg.min_contact voxel faces). `layer_air` is the same with enclosed
air spaces (oversize objects) counted as outside: any cell touching one is layer 1. `depth_air` is the centroid
depth measured from air spaces too.

Usage:  python s03_measure.py --work WORKDIR
Writes: cells.csv, cell_adjacency.npy (columns: label a, label b, shared voxel faces)
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
import mseg


def _block(args):
    work, k, c, e = args
    raw, m, cfg = mseg.raw_view(work); shape = raw.shape
    lab = np.asarray(np.load(os.path.join(work, 'labels.npy'), mmap_mode='r')[e])
    if not lab.any():
        return None
    rep = np.load(os.path.join(work, 'cell_rep.npy'), mmap_mode='r')
    uniq, inv = np.unique(lab, return_inverse=True); inv = inv.reshape(lab.shape).astype(np.int32)   # compact local ids, 0 = background
    r = np.asarray(rep[uniq])
    own = np.all((r >= [s.start for s in c]) & (r < [s.stop for s in c]), axis=1) & (uniq > 0)
    if not own.any():
        return None
    n = len(uniq)
    zz, yy, xx = np.nonzero(inv); li = inv[zz, yy, xx]
    vol = np.bincount(li, minlength=n).astype(np.float64)
    co = [np.bincount(li, weights=v, minlength=n) / np.maximum(vol, 1) for v in (zz, yy, xx)]
    d = [zz - co[0][li], yy - co[1][li], xx - co[2][li]]
    cov = np.zeros((n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = np.bincount(li, weights=d[i] * d[j], minlength=n) / np.maximum(vol, 1)
    del d
    ev, evec = np.linalg.eigh(cov + np.eye(3) * 1e-9)             # ascending eigenvalues
    axes = 2.0 * np.sqrt(5.0 * np.clip(ev, 0, None))              # full axis lengths of the equivalent ellipsoid
    major = evec[:, :, 2]
    bb = [(np.full(n, 10 ** 9), np.full(n, -1)) for _ in range(3)]
    for (lo, hi), v in zip(bb, (zz, yy, xx)):
        np.minimum.at(lo, li, v); np.maximum.at(hi, li, v)
    # verification measure: share of the cell's voxels brighter than dark_cell_level x the local bright reference
    zsm = ndi.gaussian_filter(mseg.to_z(raw[e], m), cfg['seg']['lumen_sigma'])
    bv = zsm[zz, yy, xx] > cfg['dark_cell_level'] * mseg.sample_coarse(np.load(os.path.join(work, 'bright4.npy'), mmap_mode='r'), e, 4)[zz, yy, xx]
    bright_share = np.bincount(li, weights=bv, minlength=n) / np.maximum(vol, 1); mean_z = np.bincount(li, weights=zsm[zz, yy, xx], minlength=n) / np.maximum(vol, 1)
    del zsm, bv
    a_, b_, cnt, _ = mseg.interface_reduce(inv, np.zeros(lab.shape, np.float32), 'mean_of_max')
    ok = cnt >= cfg['seg']['min_contact']
    nn = np.bincount(np.r_[a_[ok], b_[ok]], minlength=n)
    contact = np.bincount(np.r_[a_, b_], weights=np.r_[cnt, cnt], minlength=n)
    ids = np.flatnonzero(own)
    sel = own[a_] | own[b_]                       # contacts of the cells this block owns: global labels, shared voxel faces
    edges = np.c_[uniq[a_[sel]], uniq[b_[sel]], cnt[sel]].astype(np.int64)
    area = np.full(n, np.nan)
    if cfg['surface_area']:
        from skimage.measure import marching_cubes, mesh_surface_area
        for i in ids:
            sl = tuple(slice(max(int(bb[t][0][i]) - 1, 0), int(bb[t][1][i]) + 2) for t in range(3))
            msk = np.pad(inv[sl] == i, 1).astype(np.float32)
            try:
                v, f, _, _ = marching_cubes(msk, 0.5)
                area[i] = mesh_surface_area(v, f)
            except Exception:
                pass
    off = np.array([s.start for s in e])
    cen = np.stack(co, 1)[ids] + off
    depth2 = np.load(os.path.join(work, 'depth2.npy'), mmap_mode='r'); organ4 = np.load(os.path.join(work, 'organ4.npy'), mmap_mode='r')
    resp4 = np.load(os.path.join(work, 'resp4.npy'), mmap_mode='r'); bright4 = np.load(os.path.join(work, 'bright4.npy'), mmap_mode='r')
    pa = os.path.join(work, 'depth_air2.npy'); depth_air2 = np.load(pa, mmap_mode='r') if os.path.exists(pa) else depth2
    pa = os.path.join(work, 'resp_in4.npy'); resp_in4 = np.load(pa, mmap_mode='r') if os.path.exists(pa) else resp4
    pa = os.path.join(work, 'resp_in_air4.npy'); resp_in_air4 = np.load(pa, mmap_mode='r') if os.path.exists(pa) else resp_in4
    ci = np.round(cen).astype(int); rp = r[ids]
    g = lambda arr, pts, f: np.array([arr[min(p[0] // f, arr.shape[0] - 1), min(p[1] // f, arr.shape[1] - 1), min(p[2] // f, arr.shape[2] - 1)] for p in pts])
    edge = np.zeros(len(ids), bool); halo = np.zeros(len(ids), bool)
    for t in range(3):
        lo = bb[t][0][ids] + off[t]; hi = bb[t][1][ids] + off[t]
        edge |= (lo == 0) | (hi == shape[t] - 1)
        halo |= ((lo == e[t].start) & (e[t].start > 0)) | ((hi == e[t].stop - 1) & (e[t].stop < shape[t]))
    V = vol[ids]
    out = pd.DataFrame(dict(
        label=uniq[ids], volume_vox=V.astype(np.int64), eq_diameter=(6 * V / np.pi) ** (1 / 3),
        centroid_z=cen[:, 0], centroid_y=cen[:, 1], centroid_x=cen[:, 2],
        axis_major=axes[ids, 2], axis_mid=axes[ids, 1], axis_minor=axes[ids, 0],
        elongation=axes[ids, 2] / np.maximum(axes[ids, 0], 1e-6),
        major_dir_z=major[ids, 0], major_dir_y=major[ids, 1], major_dir_x=major[ids, 2],
        surface_area=area[ids], sphericity=np.pi ** (1 / 3) * (6 * V) ** (2 / 3) / area[ids],
        n_neighbours=nn[ids], contact_area_faces=contact[ids], bright_share=bright_share[ids].astype(np.float32), mean_z=mean_z[ids].astype(np.float32),
        depth=g(depth2, ci, 2).astype(np.float32), depth_air=g(depth_air2, ci, 2).astype(np.float32), organ=g(organ4, rp, 4), wall_response=g(resp4, rp, 4),
        wall_response_beneath=g(resp_in4, rp, 4), wall_response_beneath_air=g(resp_in_air4, rp, 4), bright_ref=g(bright4, rp, 4),
        bbox_z0=bb[0][0][ids] + off[0], bbox_z1=bb[0][1][ids] + off[0] + 1, bbox_y0=bb[1][0][ids] + off[1], bbox_y1=bb[1][1][ids] + off[1] + 1,
        bbox_x0=bb[2][0][ids] + off[2], bbox_x1=bb[2][1][ids] + off[2] + 1,
        edge_cut=edge, measure_halo_cut=halo))
    return out, edges


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True); a = ap.parse_args()
    work = a.work; raw, m, cfg = mseg.raw_view(work); shape = raw.shape
    tissue2 = np.load(os.path.join(work, 'tissue2.npy'), mmap_mode='r')
    tasks = [(work, k, c, e) for k, c, e in mseg.iter_blocks(shape, cfg['block'], cfg['halo']) if mseg.sample_coarse(tissue2, e, 2).any()]
    nw = mseg.n_workers(cfg, 56, (cfg['block'] + 2 * cfg['halo']) ** 3)
    mseg.log(work, f's03 measure: {len(tasks)} blocks, {nw} workers')
    with ProcessPoolExecutor(nw) as ex:
        parts = [p for p in ex.map(_block, tasks) if p is not None]
    g = pd.concat([p[0] for p in parts], ignore_index=True)
    E = np.vstack([p[1] for p in parts])          # a pair seen from two blocks: keep the larger (complete) face count
    E = E[np.lexsort((E[:, 2], E[:, 1], E[:, 0]))]
    E = E[np.r_[(E[1:, 0] != E[:-1, 0]) | (E[1:, 1] != E[:-1, 1]), True]]
    np.save(os.path.join(work, 'cell_adjacency.npy'), E.astype(np.uint32))
    t = pd.read_csv(os.path.join(work, 'cells_seg.csv')).merge(g, on='label', how='left')
    # ---- cell layers counted from the surface (labels are 1..n in table order)
    n = int(t.label.max()); flag = lambda col: np.r_[False, t[col].astype(str).str.lower().eq('true').values]
    assert (t.label.values == np.arange(1, n + 1)).all()
    air = flag('oversize'); excluded = np.r_[True, t.volume_vox.isna().values]
    # dark cells: too few bright voxels to be tissue AND reaching the outside directly or through other such cells
    dim = np.r_[False, (t.bright_share < cfg['dark_cell_share']).values] & ~air & ~excluded
    t['dark_cell'] = mseg.cell_layers(n, E, flag('surface_cell') & dim, np.zeros(n + 1, bool), ~dim, False, cfg['seg']['min_contact'])[1:] > 0
    for col, as_out in (('layer', False), ('layer_air', True)):
        t[col] = mseg.cell_layers(n, E, flag('surface_cell'), air.copy(), excluded.copy(), as_out, cfg['seg']['min_contact'])[1:]
    t0, t1 = cfg['class_thresholds']
    t['wall_class'] = np.select([t.wall_response < t0, t.wall_response > t1], ['objects_only', 'walls_resolved'], 'transition')
    for col in ('wall_response_beneath', 'wall_response_beneath_air'):     # class of the tissue beneath the surface (= own class in the interior)
        t[col.replace('response', 'class')] = np.select([t[col] < t0, t[col] > t1], ['objects_only', 'walls_resolved'], 'transition')
    t['near_surface'] = t.depth < cfg['near_surface_depth']
    vs = float(cfg['voxel_size_um'])
    if vs != 1.0:
        t['volume_um3'] = t.volume_vox * vs ** 3; t['eq_diameter_um'] = t.eq_diameter * vs; t['surface_area_um2'] = t.surface_area * vs ** 2; t['depth_um'] = t.depth * vs
    off = [s.start for s in mseg.parse_crop(cfg['crop'], m['shape'])]
    for i, ax in enumerate('zyx'):
        t[f'centroid_{ax}_stack'] = t[f'centroid_{ax}'] + off[i]
    t.to_csv(os.path.join(work, 'cells.csv'), index=False)
    lay = lambda col: ', '.join(f'{k}: {int((t[col] == k).sum())}' for k in (1, 2, 3)) + f', deeper: {int((t[col] > 3).sum())}, not connected to a surface: {int((t[col] == -1).sum())}'
    mseg.log(work, f"verification: {int(t.dark_cell.sum())} dark cells (bright share < {cfg['dark_cell_share']}, connected to the outside); "
                   f"{int((dim[1:] & ~t.dark_cell.values).sum())} further cells below that share are enclosed by tissue and not flagged")
    mseg.log(work, f'cell layers from the outer surface - {lay("layer")}')
    mseg.log(work, f'cell layers with air spaces as outside - {lay("layer_air")}; contacts stored: {len(E)}')
    if 'region_rim' in t:
        nr = int(t.region_rim.astype(str).str.lower().eq('true').sum())
        mseg.log(work, f'turned crop box: {nr} of {len(t)} cells touch a cell that was left out (region_rim): they are whole, but their neighbour count is incomplete')
    mseg.log(work, f'cells measured {int(t.volume_vox.notna().sum())} of {len(t)}; edge-cut {int(t.edge_cut.sum())}; '
                   + '; '.join(f'{k}: n {len(v)}, median volume {v.volume_vox.median():.0f}' for k, v in t.groupby('wall_class')))


if __name__ == '__main__':
    main()
