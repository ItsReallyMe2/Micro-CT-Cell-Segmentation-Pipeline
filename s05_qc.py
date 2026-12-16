#!/usr/bin/env python
"""
s05_qc.py - quality report of a finished run (no ground truth needed).

  qc/summary_by_class.csv, qc/summary_by_organ.csv   counts, sizes, fragment/giant tails, confidence
  qc/seams.csv                                       cells next to block seams vs. elsewhere; unlabelled tissue
  qc/summary_by_layer.csv                            the same per cell layer counted from the surface (1 = outermost)
  qc/crossband_calibration.csv (+ _bins.csv)         are walls detectable? cross-band test vs. wall response, this scan
  qc/organXXX.png                                    raw + cell outlines + evidence tier for the largest organs

Usage:  python s05_qc.py --work WORKDIR [--crossband-cubes 160] [--n-organs 8]
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import mseg


def _tails(v):
    med = v.median()
    return pd.Series(dict(n_cells=len(v), median_volume=med, eq_diameter=(6 * med / np.pi) ** (1 / 3),
                          frac_fragments=(v < med / 8).mean(), frac_giants=(v > 8 * med).mean(),
                          p95_over_p5=v.quantile(.95) / max(v.quantile(.05), 1)))


def _xb(args):
    work, cz, n = args
    raw, m, cfg = mseg.raw_view(work)
    c = mseg.to_z(raw[tuple(slice(int(ci - n // 2), int(ci + n // 2)) for ci in cz)], m)
    r = mseg.crossband(c, m['dog_noise']); r.update(z=int(cz[0]), y=int(cz[1]), x=int(cz[2]))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True)
    ap.add_argument('--crossband-cubes', type=int, default=160); ap.add_argument('--n-organs', type=int, default=8)
    a = ap.parse_args(); work = a.work; qc = os.path.join(work, 'qc'); os.makedirs(qc, exist_ok=True)
    raw, m, cfg = mseg.raw_view(work); shape = raw.shape
    t = mseg.read_cells(work)
    ok = t[~t.edge_cut & ~t.oversize]
    if 'dark_cell' in t:
        mseg.log(work, f's05 qc: {int(t.dark_cell.sum())} cells flagged dark_cell (kept in the summaries below)')
    mseg.log(work, f's05 qc: {len(t)} measured objects, {int(t.oversize.sum())} oversize (excluded below), {int(t.edge_cut.sum())} cut by the volume edge (excluded below)')
    # ---- summaries
    by_class = ok.groupby('wall_class').apply(lambda g: pd.concat([_tails(g.volume_vox), pd.Series(dict(
        share_with_lumen=g.has_lumen.mean(), share_merged=(g.n_pieces > 1).mean(), share_surface=g.surface_cell.mean(),
        persistence_median=g.persistence.median(), persistence_p10=g.persistence.quantile(.1), bright_ref_median=g.bright_ref.median(),
        share_tier1=(g.evidence_tier == 1).mean(), share_tier2=(g.evidence_tier == 2).mean(), share_tier3=(g.evidence_tier == 3).mean()))]))
    by_class.to_csv(os.path.join(qc, 'summary_by_class.csv'))
    by_organ = ok.groupby(['organ', 'wall_class']).volume_vox.apply(_tails).unstack()
    by_organ = by_organ.join(ok.groupby(['organ', 'wall_class']).bright_ref.median().rename('bright_ref_median'))
    by_organ.to_csv(os.path.join(qc, 'summary_by_organ.csv'))
    mseg.log(work, 's05 qc summary by class:\n' + by_class.round(3).to_string())
    # ---- per cell layer (1 = touches the outside; 6 = layer 6 and deeper; -1 = not connected to a surface)
    if 'layer' in ok:
        rows = []
        for col in ('layer', 'layer_air'):
            for k, g in ok.groupby(ok[col].clip(upper=6)):
                rows.append(dict(surface='outer surface' if col == 'layer' else 'outer surface + air spaces', layer=int(k), n_cells=len(g),
                                 median_volume=g.volume_vox.median(), frac_below_100_vox=(g.volume_vox < 100).mean(), median_depth=g.depth.median(),
                                 median_sphericity=g.sphericity.median(), median_elongation=g.elongation.median(), persistence_median=g.persistence.median(),
                                 share_tier1=(g.evidence_tier == 1).mean(), share_tier2=(g.evidence_tier == 2).mean(), share_tier3=(g.evidence_tier == 3).mean()))
        by_layer = pd.DataFrame(rows); by_layer.to_csv(os.path.join(qc, 'summary_by_layer.csv'), index=False)
        mseg.log(work, 's05 qc summary by cell layer:\n' + by_layer.round(3).to_string(index=False))
    # ---- seams: cells whose representative point is within 8 voxels of a block-core face
    B = cfg['block']; near = np.zeros(len(ok), bool)
    for ax in 'zyx':
        r = ok[f'rep_{ax}'].values % B
        near |= (r < 8) | (r >= B - 8)
    labels = np.load(os.path.join(work, 'labels.npy'), mmap_mode='r'); tissue2 = np.load(os.path.join(work, 'tissue2.npy'), mmap_mode='r')
    tis = 0; unl = 0
    er = m.get('peel_applied_in_segmentation')    # erode mode: the eroded rim is unlabelled on purpose, not counted here
    dmap = np.load(os.path.join(work, 'depth_air2.npy' if er['air'] else 'depth2.npy'), mmap_mode='r') if er else None
    rin = np.load(os.path.join(work, 'resp_in_air4.npy' if er['air'] else 'resp_in4.npy'), mmap_mode='r') if er and er.get('pclass', 'all') != 'all' else None
    for z in range(0, shape[0], 16):
        tz = np.asarray(tissue2[min(z // 2, tissue2.shape[0] - 1)]) > 0
        if er:
            ez = np.asarray(dmap[min(z // 2, dmap.shape[0] - 1)]).astype(np.float32) < er['n']
            if er.get('pclass', 'all') != 'all':
                ez &= np.repeat(np.repeat(mseg.low_class_mask(np.asarray(rin[min(z // 4, rin.shape[0] - 1)]), er['pclass'], cfg['class_thresholds']), 2, 0), 2, 1)[:ez.shape[0], :ez.shape[1]]
            tz &= ~ez
        tz = np.repeat(np.repeat(tz, 2, 0), 2, 1)[:shape[1], :shape[2]]
        tis += int(tz.sum()); unl += int((tz & (np.asarray(labels[z]) == 0)).sum())
    seam_rows = []
    for k, g in ok.groupby('wall_class'):
        nr = near[ok.wall_class.values == k]
        seam_rows.append(dict(wall_class=k, n_near_seam=int(nr.sum()), n_elsewhere=int((~nr).sum()),
                              median_volume_near_seam=g.volume_vox[nr].median(), median_volume_elsewhere=g.volume_vox[~nr].median(),
                              fragments_near_seam=(g.volume_vox[nr] < g.volume_vox.median() / 8).mean(),
                              fragments_elsewhere=(g.volume_vox[~nr] < g.volume_vox.median() / 8).mean()))
    seams = pd.DataFrame(seam_rows)
    seams['unlabelled_tissue_fraction'] = unl / max(tis, 1)
    seams['cells_written_below_90pct'] = int((t.written_frac < 0.9).sum()); seams['cells_cut_by_halo'] = int(t.halo_cut.sum())
    seams.to_csv(os.path.join(qc, 'seams.csv'), index=False)
    mseg.log(work, 'seam check:\n' + seams.round(3).to_string(index=False))
    # ---- cross-band calibration on this scan
    if a.crossband_cubes > 0:
        n = 40; resp4 = np.load(os.path.join(work, 'resp4.npy')); depth2 = np.load(os.path.join(work, 'depth2.npy'), mmap_mode='r')
        d4 = np.asarray(depth2[::2, ::2, ::2]).astype(np.float32)
        s = tuple(min(x, y) for x, y in zip(resp4.shape, d4.shape))
        okv = d4[:s[0], :s[1], :s[2]] > 0.5 * n * np.sqrt(3) + 2          # cube fully inside tissue
        idx = np.argwhere(okv); rv = resp4[:s[0], :s[1], :s[2]][okv]
        rng = np.random.default_rng(0); cen = []
        edges = [0, .45, .6, .75, .9, 1.05, 1.2, 1.4, 1.6, 9]; per = max(a.crossband_cubes // (len(edges) - 1), 1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            cand = idx[(rv >= lo) & (rv < hi)]; rng.shuffle(cand); kk = 0
            for p in cand[:5000]:
                cz = p * 4
                if np.any(cz - n // 2 < 0) or np.any(cz + n // 2 > np.array(shape)):
                    continue
                if cen and np.abs(np.array(cen) - cz).max(1).min() < n:
                    continue
                cen.append(cz); kk += 1
                if kk == per:
                    break
        if not cen:                               # a thin box: no cube of this size lies completely inside tissue
            mseg.log(work, f'cross-band wall test skipped: no cube of {n} voxels fits into the tissue of this box '
                           f'(a thin crop; --crop-margin gives the test room)')
        else:
            with ProcessPoolExecutor(mseg.n_workers(cfg)) as ex:
                xb = pd.DataFrame(list(ex.map(_xb, [(work, c, n) for c in cen])))
            xb['wall_response'] = [float(resp4[tuple(np.array([r.z, r.y, r.x]) // 4)]) for r in xb.itertuples()]
            xb.to_csv(os.path.join(qc, 'crossband_calibration.csv'), index=False)
            bins = xb.groupby(pd.cut(xb.wall_response, edges), observed=True).agg(
                cubes=('z_wall', 'size'), share_walls_detected=('z_wall', lambda v: (v > 2).mean()), z_wall_median=('z_wall', 'median'),
                seeds=('seeds', 'mean'), seeds_surrogate=('seeds_surr', 'mean'))
            bins.to_csv(os.path.join(qc, 'crossband_calibration_bins.csv'))
            mseg.log(work, f'cross-band wall test ({len(xb)} cubes; class thresholds in use {cfg["class_thresholds"]}):\n' + bins.round(2).to_string())
    # ---- pictures
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries
    conf = np.zeros(int(m['n_cells']) + 1, np.float32); conf[t.label.values] = t.evidence_tier.values
    big = ok.groupby('organ').size().sort_values(ascending=False).head(a.n_organs).index
    for organ in big:
        g = ok[ok.organ == organ]
        z = int(g.centroid_z.median()); y0, y1 = int(g.bbox_y0.min()), int(g.bbox_y1.max()); x0, x1 = int(g.bbox_x0.min()), int(g.bbox_x1.max())
        cy, cx = int(g.centroid_y.median()), int(g.centroid_x.median()); h = 150
        win = (z, slice(max(cy - h, y0, 0), min(cy + h, y1)), slice(max(cx - h, x0, 0), min(cx + h, x1)))
        im = mseg.to_z(raw[win], m); L = np.asarray(labels[win]); b = find_boundaries(L, mode='inner')
        gim = np.clip(im / 20.0, 0, 1)
        fig, axs = plt.subplots(1, 3, figsize=(21, 7.5))
        axs[0].imshow(gim, cmap='gray', interpolation='nearest'); axs[0].set_title(f'organ {organ}: raw, z = {z}')
        rgb = np.stack([gim] * 3, -1); rgb[b] = [1, .85, 0]; axs[1].imshow(rgb, interpolation='nearest'); axs[1].set_title(f'cell outlines ({len(np.unique(L)) - 1} cells in view)')
        cm = np.where(L > 0, conf[L], np.nan); i2 = axs[2].imshow(cm, cmap='viridis', vmin=1, vmax=3, interpolation='nearest')
        axs[2].set_title('evidence tier (1 not above noise, 2 above noise, 3 above texture)'); plt.colorbar(i2, ax=axs[2], fraction=0.04, ticks=[1, 2, 3])
        for ax_ in axs: ax_.axis('off')
        fig.tight_layout(); fig.savefig(os.path.join(qc, f'organ{int(organ):03d}.png'), dpi=70); plt.close(fig)
    mseg.log(work, f'qc pictures for organs {list(map(int, big))}')


if __name__ == '__main__':
    main()
