#!/usr/bin/env python
"""
s01_masks.py - tissue mask, organ instances, depth from the organ surface, wall-contrast confidence class.

  tissue   : on a 2x MAX-pooled copy (thin walls survive), dark space connected to the stack border is "outside";
             everything else (including enclosed lumens) is tissue. The sample tube is recognised as a thin
             shell spanning the stack and removed.
  organs   : touching organs are split where the neck between them is narrower than organ_tau x the smaller
             organ's inscribed radius (same dimensionless rule as for cells).
  depth    : Euclidean distance to the tissue surface, native voxels.
  class    : wall-contrast response R = local mean of the positive multi-scale band-pass response (noise units);
             1 objects-only (R < t0), 2 transition, 3 walls-resolved (R > t1).

Usage:  python s01_masks.py --work WORKDIR
Writes: tissue2.npy (uint8, 1/2 res), depth2.npy (float16, 1/2 res), organ4.npy (uint16, 1/4 res),
        resp4.npy, resp_in4.npy, bright4.npy (float32, 1/4 res), organs.csv, qc_masks.png
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
import mseg


def _resp_block(args):
    work, c, e = args
    raw, m, cfg = mseg.raw_view(work)
    tis = mseg.sample_coarse(np.load(os.path.join(work, 'tissue2.npy'), mmap_mode='r'), e, 2) > 0
    cz = tuple(slice(a.start // 4, -(-a.stop // 4)) for a in c)
    shp = tuple(s.stop - s.start for s in cz)
    if not tis.any():
        zero = np.zeros(shp, np.float32)
        return cz, zero, zero, zero, zero
    z = mseg.to_z(raw[e], m); k = cfg['resp_k']
    rmax = np.full(z.shape, -np.inf, np.float32)
    for s in cfg['resp_sigmas']:
        np.maximum(rmax, (ndi.gaussian_filter(z, s * k) - ndi.gaussian_filter(z, s)) / (k - 1), out=rmax)
    w = np.clip(rmax, 0, None) * tis
    inner = tuple(slice(a.start - b.start, a.stop - b.start) for a, b in zip(c, e))
    def pool(v):
        v = v[inner]; pad = [(0, (-s) % 4) for s in v.shape]
        v = np.pad(v, pad); zz, yy, xx = v.shape
        return v.reshape(zz // 4, 4, yy // 4, 4, xx // 4, 4).mean(axis=(1, 3, 5))
    zs = ndi.gaussian_filter(z, cfg['seg']['lumen_sigma']) * tis
    return (cz, pool(w).astype(np.float32), pool(tis.astype(np.float32)).astype(np.float32),
            pool(zs).astype(np.float32), pool(zs * zs).astype(np.float32))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True); a = ap.parse_args()
    work = a.work; raw, m, cfg = mseg.raw_view(work); shape = raw.shape
    mseg.log(work, f's01 masks: volume {shape}')
    # ---- 2x max-pooled, normalised copy
    s2 = tuple(-(-s // 2) for s in shape); mp = np.zeros(s2, np.float32)
    step = 64
    for z0 in range(0, shape[0], step):
        blk = mseg.maxpool2(np.ascontiguousarray(raw[z0:z0 + step]))
        mp[z0 // 2:z0 // 2 + blk.shape[0]] = mseg.to_z(blk, m)
    sm = ndi.gaussian_filter(mp, 0.7); del mp
    dark = sm < cfg['dark_t']
    lab, _ = ndi.label(dark)
    border = np.zeros(s2, bool); border[[0, -1]] = True; border[:, [0, -1]] = True; border[:, :, [0, -1]] = True
    out_ids = np.unique(lab[border & dark]); out_ids = out_ids[out_ids > 0]
    lut = np.zeros(int(lab.max()) + 1, bool); lut[out_ids] = True
    tissue = ~lut[lab]; del lab, dark, border
    tissue = ndi.binary_opening(tissue, iterations=1)
    # ---- sample tube: thin shell persisting along z on a large circle; drop it and everything outside it
    ncpu = os.cpu_count() or 1
    tube = mseg.fit_tube(tissue, mseg.edt(tissue, ncpu) * 2.0, cfg)
    if tube is None:
        mseg.log(work, 'no sample tube found in the field of view')
    else:
        for z2 in range(s2[0]):
            tissue[z2][mseg.tube_outside_mask_slice(tube, z2, s2[1:], cfg['tube_margin'])] = False
        mseg.log(work, f'sample tube fitted in {tube["n_bands"]} z-bands; radius {np.polyval(tube["r"], 0) * 2:.0f} -> '
                       f'{np.polyval(tube["r"], s2[0]) * 2:.0f} voxels, centre shift along the stack '
                       f'{abs(np.polyval(tube["cy"], s2[0]) - np.polyval(tube["cy"], 0)) * 2:.0f} / '
                       f'{abs(np.polyval(tube["cx"], s2[0]) - np.polyval(tube["cx"], 0)) * 2:.0f} voxels (y / x)')
    m['tube'] = tube
    # ---- components: drop small and faint ones (artefact sheets)
    comp, nc = ndi.label(tissue)
    vol = np.bincount(comp.ravel())
    mean_z = np.asarray(ndi.mean(sm, comp, index=np.arange(nc + 1))) if nc else np.zeros(1)
    keep = (vol * 8 >= cfg['min_organ_vox']) & (mean_z >= cfg['min_component_mean_z']); keep[0] = False
    big = np.flatnonzero(vol * 8 >= cfg['min_organ_vox']); big = big[big > 0]
    comps = pd.DataFrame(dict(component=big, volume_vox=vol[big] * 8, mean_z=mean_z[big], kept=keep[big])).sort_values('volume_vox', ascending=False)
    comps.to_csv(os.path.join(work, 'tissue_components.csv'), index=False)
    mseg.log(work, f'tissue components: {int(keep.sum())} kept, {int((~keep[big]).sum())} above the size limit dropped as too faint')
    tissue = keep[comp]; del comp
    if cfg['mask_refine']:                        # --tight-mask
        n0 = int(tissue.sum())
        tissue, ninv = mseg.refine_tissue_mask(sm, tissue, cfg['dark_t'], cfg['mask_refine_frac'], cfg['mask_refine_width'], cfg['bright_window'], cfg['mask_refine_trim'])
        tissue = ndi.binary_opening(tissue, iterations=1)
        comp, nc = ndi.label(tissue); vol = np.bincount(comp.ravel())
        mean_z = np.asarray(ndi.mean(sm, comp, index=np.arange(nc + 1))) if nc else np.zeros(1)
        keep = (vol * 8 >= cfg['min_organ_vox']) & (mean_z >= cfg['min_component_mean_z']); keep[0] = False
        tissue = keep[comp]; del comp
        m['mask_refine'] = dict(frac=cfg['mask_refine_frac'], width=cfg['mask_refine_width'], trim=cfg['mask_refine_trim'], removed_share=float(1 - tissue.sum() / max(n0, 1)), components=int(keep.sum()))
        mseg.log(work, f"tight mask: outside advanced into dark space (< max({cfg['dark_t']}, {cfg['mask_refine_frac']} x local bright level), unlimited through channels >= {cfg['mask_refine_width']:g} voxels, elsewhere at most {cfg['mask_refine_trim']:g} voxels deep): "
                       f"{100 * m['mask_refine']['removed_share']:.2f} % of the mask removed; tissue components now {int(keep.sum())}")
    del sm
    np.save(os.path.join(work, 'tissue2.npy'), tissue.astype(np.uint8))
    # ---- depth from the surface (native voxels) and organ instances by the neck rule
    depth = mseg.edt(tissue, ncpu) * 2.0
    np.save(os.path.join(work, 'depth2.npy'), depth.astype(np.float16))
    pad = [(0, s % 2) for s in s2]
    t4 = np.pad(tissue, pad).reshape(-(-s2[0] // 2), 2, -(-s2[1] // 2), 2, -(-s2[2] // 2), 2).max(axis=(1, 3, 5))
    d4 = ndi.gaussian_filter(np.pad(depth, pad).reshape(t4.shape[0], 2, t4.shape[1], 2, t4.shape[2], 2).max(axis=(1, 3, 5)), 1.0) * t4
    del depth
    np.save(os.path.join(work, 'depth4_smooth.npy'), d4.astype(np.float16))
    organ4, ncores = mseg.split_by_neck(d4, t4, cfg['organ_tau'], cfg['organ_min_radius'])
    np.save(os.path.join(work, 'organ4.npy'), organ4)
    ov = np.bincount(organ4.ravel()); ov[0] = 0
    org = pd.DataFrame(dict(organ=np.flatnonzero(ov), volume_vox=ov[ov > 0] * 64))
    org.to_csv(os.path.join(work, 'organs.csv'), index=False)
    mseg.log(work, f'organs: {len(org)} (from {ncores} cores); largest volumes {org.volume_vox.head(6).tolist()}')
    # ---- wall-contrast response, in parallel blocks
    s4 = tuple(-(-s // 4) for s in shape); num = np.zeros(s4, np.float32); den = np.zeros(s4, np.float32)
    b1 = np.zeros(s4, np.float32); b2 = np.zeros(s4, np.float32)
    tasks = [(work, c, e) for _, c, e in mseg.iter_blocks(shape, 256, 40)
             if mseg.sample_coarse(tissue, c, 2).any()]
    nw = mseg.n_workers(cfg, 24, 336 ** 3)
    mseg.log(work, f'response map: {len(tasks)} blocks with tissue, {nw} workers')
    with ProcessPoolExecutor(nw) as ex:
        for cz, w, t, m1, m2 in ex.map(_resp_block, tasks):
            tgt = tuple(slice(s.start, s.start + n) for s, n in zip(cz, w.shape))
            for dst, src in ((num, w), (den, t), (b1, m1), (b2, m2)):
                dst[tgt] = src[:dst[tgt].shape[0], :dst[tgt].shape[1], :dst[tgt].shape[2]]
    g = cfg['resp_window'] / 4.0
    resp = ndi.gaussian_filter(num, g) / np.maximum(ndi.gaussian_filter(den, g), 1e-3)
    resp[den <= 0] = 0
    np.save(os.path.join(work, 'resp4.npy'), resp.astype(np.float32))
    # the same response read from beneath the surface (the organ edge raises it in the outermost cells); used to decide
    # where peeling applies when it is restricted to low-confidence tissue
    depth4 = np.asarray(np.load(os.path.join(work, 'depth2.npy'), mmap_mode='r')[::2, ::2, ::2]).astype(np.float32)
    resp_in = mseg.interior_response(resp, depth4, organ4, cfg['peel_class_depth']); del depth4
    np.save(os.path.join(work, 'resp_in4.npy'), resp_in)
    # local bright reference of the tissue: local mean + one local s.d. of the smoothed intensity (tissue voxels only)
    gb = cfg['bright_window'] / 4.0; wb = np.maximum(ndi.gaussian_filter(den, gb), 1e-3)
    mu = ndi.gaussian_filter(b1, gb) / wb
    bright = mu + np.sqrt(np.clip(ndi.gaussian_filter(b2, gb) / wb - mu * mu, 0, None))
    bright[den <= 0] = 0
    np.save(os.path.join(work, 'bright4.npy'), bright.astype(np.float32)); del b1, b2, mu, wb
    m['bright_ref_quantiles_5_50_95'] = np.quantile(bright[den > 0.5], [.05, .5, .95]).round(2).tolist()
    t0, t1 = cfg['class_thresholds']; inside = den > 0.5
    share = [float((resp[inside] < t0).mean()), float(((resp[inside] >= t0) & (resp[inside] <= t1)).mean()), float((resp[inside] > t1).mean())]
    m['tissue_fraction'] = float(tissue.mean()); m['class_share_objects_transition_walls'] = share
    rim = inside & (resp_in != resp.astype(np.float32))
    cl = lambda r: np.digitize(r, [t0, t1])
    m['class_beneath'] = dict(depth=float(cfg['peel_class_depth']), tissue_share_read_from_beneath=float(rim.sum() / max(inside.sum(), 1)),
                              share_of_those_changing_class=float((cl(resp_in[rim]) != cl(resp[rim])).mean()) if rim.any() else 0.0)
    mseg.log(work, f"wall class beneath the surface: {100 * m['class_beneath']['tissue_share_read_from_beneath']:.1f} % of the tissue lies within {cfg['peel_class_depth']:g} voxels of the surface "
                   f"above an interior of the same organ; {100 * m['class_beneath']['share_of_those_changing_class']:.1f} % of it has a different class than by its own response")
    m['n_organs'] = int(len(org)); mseg.save_manifest(work, m)
    mseg.log(work, f'tissue fraction {tissue.mean():.4f}; class shares objects-only/transition/walls-resolved {np.round(share, 3).tolist()}')
    # ---- QC picture: three orthogonal mid-planes of raw, organs, class
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    cls = np.where(den > 0.5, np.digitize(resp, [t0, t1]) + 1, 0)
    fig, axs = plt.subplots(3, 3, figsize=(18, 18))
    for j, ax in enumerate(range(3)):
        i = shape[ax] // 2; sl = [slice(None)] * 3
        sl[ax] = i; axs[0, j].imshow(np.asarray(raw[tuple(sl)]), cmap='gray'); axs[0, j].set_title(f'raw, axis {ax} = {i}')
        sl[ax] = i // 4; o = organ4[tuple(sl)].astype(float); o[o == 0] = np.nan
        axs[1, j].imshow(o % 20, cmap='tab20', interpolation='nearest'); axs[1, j].set_title('organ id (mod 20)')
        axs[2, j].imshow(cls[tuple(sl)], cmap='viridis', vmin=0, vmax=3, interpolation='nearest'); axs[2, j].set_title('class 1 objects / 2 transition / 3 walls')
    for a_ in axs.ravel(): a_.axis('off')
    fig.tight_layout(); fig.savefig(os.path.join(work, 'qc_masks.png'), dpi=60)


if __name__ == '__main__':
    main()
