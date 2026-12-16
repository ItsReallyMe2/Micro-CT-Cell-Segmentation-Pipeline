#!/usr/bin/env python
"""
s02_segment.py - cell segmentation of the whole volume in overlapping blocks, one process per core.

Per block (core + halo): band-pass seeds -> watershed pieces -> lumen-neck merge (mseg.segment_block).
Stitching without label matching: every cell has a representative seed point; a block keeps exactly the
cells whose representative point lies in its core and writes them completely (they may reach into the halo).
Because neighbouring blocks compute the same cells from the same voxels, the cells tile across seams.
Voxels are written first-come in fixed block order, so the result is reproducible.

Peel mode 'erode' (config): cells are created only where the depth below the surface is >= peel_n voxels; the
default seed-free rim and the growing of surface cells to the tissue surface are then switched off. With peel_air
the depth is measured from enclosed air spaces as well; these are only known after a segmentation, so run
`--first-pass` (a standard segmentation that writes the air maps) before the final pass. run_all.sh does this.

Usage:  python s02_segment.py --work WORKDIR [--first-pass]
Writes: labels.npy (uint32, one integer per cell, 0 = not a cell), cells_seg.csv (per-cell evidence),
        cell_rep.npy (representative point of every cell),
        air2.npy, depth_air2.npy (1/2 res: enclosed air spaces = oversize objects; depth measured from them too)
"""
import argparse, os, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
from skimage.segmentation import expand_labels
import mseg


def _block(args):
    work, k, c, e, erode_n, use_air, pclass, in_region = args
    raw, m, cfg = mseg.raw_view(work); seg = cfg['seg']
    tissue = mseg.sample_coarse(np.load(os.path.join(work, 'tissue2.npy'), mmap_mode='r'), e, 2) > 0
    inner = tuple(slice(a.start - b.start, a.stop - b.start) for a, b in zip(c, e))
    if not tissue[inner].any():
        return k, None, 0
    z = mseg.to_z(raw[e], m)
    bright = mseg.sample_coarse(np.load(os.path.join(work, 'bright4.npy'), mmap_mode='r'), e, 4)
    seg_mask = None
    if erode_n > 0:                               # peel mode 'erode': no cells within erode_n voxels of the surface
        dmap = np.load(os.path.join(work, 'depth_air2.npy' if use_air else 'depth2.npy'), mmap_mode='r')
        eroded = mseg.sample_coarse(dmap, e, 2).astype(np.float32) < erode_n
        if pclass != 'all':                       # erosion only above low-confidence tissue; elsewhere a normal surface
            rin = np.load(os.path.join(work, 'resp_in_air4.npy' if use_air else 'resp_in4.npy'), mmap_mode='r')
            eroded &= mseg.low_class_mask(mseg.sample_coarse(rin, e, 4), pclass, cfg['class_thresholds'])
        seg_mask = tissue & ~eroded; del eroded
    partial = seg_mask is not None and pclass != 'all'
    lab, info = mseg.segment_block(z, tissue, m['dog_noise'], seg, bright=bright, seg_mask=seg_mask, keep_rim=partial)
    del z, bright
    n = int(lab.max())
    if n == 0:
        return k, None, 0
    if cfg['fill_surface'] and (seg_mask is None or partial):   # grow cells through the seed-free rim up to the tissue surface
        grown = expand_labels(lab, distance=seg['peel'] + 1)
        fill = (lab == 0) & (tissue if seg_mask is None else seg_mask)
        lab[fill] = grown[fill]; del grown, fill
    rep = info['rep'] + np.array([s.start for s in e])
    own = np.all((rep >= [s.start for s in c]) & (rep < [s.stop for s in c]), axis=1); own[0] = False
    lost = np.zeros(n + 1, bool)
    if in_region:                                 # turned crop box: a cell is kept, whole, when its centre point lies inside
        inside = mseg.region_at(mseg.crop_region(cfg, m['shape']), rep); inside[0] = True
        own &= inside
        for ax in range(3):                       # ... and flagged when a cell it touches is not kept (neighbours incomplete)
            a_ = lab[tuple(slice(0, -1) if i == ax else slice(None) for i in range(3))]
            b_ = lab[tuple(slice(1, None) if i == ax else slice(None) for i in range(3))]
            mm = (a_ != b_) & (a_ > 0) & (b_ > 0); pa, pb = a_[mm], b_[mm]
            lost[pa[~inside[pb]]] = True; lost[pb[~inside[pa]]] = True
    ids = np.flatnonzero(own)
    if len(ids) == 0:
        return k, None, 0
    lut = np.zeros(n + 1, np.uint32); lut[ids] = np.arange(1, len(ids) + 1)
    out = lut[lab]
    bound = tissue if seg_mask is None else seg_mask     # erode mode: 'surface' = the eroded boundary (cells are cut there)
    surf = np.zeros(len(ids) + 1, bool); surf[np.unique(out[ndi.binary_dilation(~bound) & (out > 0)])] = True
    face = np.zeros(out.shape, bool)              # block faces that are not faces of the volume: a cell here was cut by the halo
    shape = raw.shape
    for ax in range(3):
        sl = [slice(None)] * 3
        if e[ax].start > 0:
            sl[ax] = 0; face[tuple(sl)] = True
        sl = [slice(None)] * 3
        if e[ax].stop < shape[ax]:
            sl[ax] = -1; face[tuple(sl)] = True
    cut = np.zeros(len(ids) + 1, bool); cut[np.unique(out[face])] = True
    vol = np.bincount(out.ravel(), minlength=len(ids) + 1)
    nz = np.nonzero(out)
    bb = tuple(slice(int(v.min()), int(v.max()) + 1) for v in nz)
    path = os.path.join(work, 'blocks', f'block_{k:05d}.npz')
    np.savez(path, labels=out[bb], origin=np.array([e[i].start + bb[i].start for i in range(3)]),
             rep=rep[ids], n_pieces=info['n_pieces'][ids], seed_snr=info['seed_snr'][ids], lumen_frac=info['lumen_frac'][ids],
             persistence=info['persistence'][ids], lumen_radius=info['lumen_radius'][ids],
             vol=vol[1:], surface=surf[1:], halo_cut=cut[1:], region_rim=lost[ids])
    return k, path, len(ids)


def _texture_null(args):
    """Persistence of 'cells' found in phase-randomised copies of one dense-tissue cube (same power spectrum,
    no cell structure), and in the real cube, with identical seeding and watershed."""
    work, cz, n = args
    raw, m, cfg = mseg.raw_view(work)
    c = mseg.to_z(raw[tuple(slice(int(v - n // 2), int(v + n // 2)) for v in cz)], m)
    nullcfg = dict(cfg['seg']); nullcfg.update(tau=1e9, peel=0, min_cell=0, lumen_t=-1e9)
    def pers(vol):                               # cells whose seed lies at least 8 voxels inside the cube
        lab, info = mseg.segment_block(vol, np.ones(vol.shape, bool), m['dog_noise'], nullcfg)
        keep = np.all((info['rep'] >= 8) & (info['rep'] < n - 8), axis=1); keep[0] = False
        v = info['persistence'][keep]; return v[np.isfinite(v)]
    seed0 = int(cz[0]) * 1000003 + int(cz[1]) * 1009 + int(cz[2])
    return np.concatenate([pers(mseg._surrogate(c, seed0 + s)) for s in range(8)]), pers(c)


def texture_null(work, raw, m, cfg, n=40, max_cubes=120):
    """Cubes lying completely in objects-only tissue; returns (null persistences, real persistences, n cubes)."""
    resp4 = np.load(os.path.join(work, 'resp4.npy')); d4 = np.asarray(np.load(os.path.join(work, 'depth2.npy'), mmap_mode='r')[::2, ::2, ::2]).astype(np.float32)
    s = tuple(min(x, y) for x, y in zip(resp4.shape, d4.shape)); resp4 = resp4[:s[0], :s[1], :s[2]]; d4 = d4[:s[0], :s[1], :s[2]]
    t0 = cfg['class_thresholds'][0]; h = n // 8                      # half cube in 1/4-res units
    ok = (resp4 < t0) & (d4 > n / 2 + 2)
    idx = np.argwhere(ok); idx = idx[np.argsort(-d4[ok], kind='stable')]; cen = []
    for p in idx:
        lo = p - h; hi = p + h
        if np.any(lo < 0) or np.any(hi > np.array(s)):
            continue
        box = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        if d4[box].min() <= 0 or (resp4[box] < t0).mean() < 0.9:
            continue
        cz = p * 4
        if cen and np.abs(np.array(cen) - cz).max(1).min() < n // 2:      # cubes may overlap by half
            continue
        cen.append(cz)
        if len(cen) == max_cubes:
            break
    if len(cen) < 5:
        return None, None, len(cen)
    with ProcessPoolExecutor(mseg.n_workers(cfg)) as ex:
        res = list(ex.map(_texture_null, [(work, c, n) for c in cen]))
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]), len(cen)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True)
    ap.add_argument('--first-pass', action='store_true', help="standard segmentation without erosion; needed before the final pass of peel mode 'erode' with peel_air")
    a = ap.parse_args()
    work = a.work; raw, m, cfg = mseg.raw_view(work); shape = raw.shape
    erode_n = float(cfg['peel_n']) if cfg['peel_mode'] == 'erode' and not a.first_pass else 0.0
    use_air = bool(cfg['peel_air']) and erode_n > 0
    pclass = cfg['peel_class'] if erode_n > 0 else 'all'
    if pclass != 'all' and not os.path.exists(os.path.join(work, 'resp_in_air4.npy' if use_air else 'resp_in4.npy')):
        raise SystemExit('peel_class needs resp_in4.npy: re-run s01_masks.py (and, with peel_air, s02_segment.py --first-pass) with this code version')
    if use_air and not os.path.exists(os.path.join(work, 'depth_air2.npy')):
        raise SystemExit("peel mode 'erode' with peel_air needs the air maps of a first pass: run `s02_segment.py --work ... --first-pass` first")
    os.makedirs(os.path.join(work, 'blocks'), exist_ok=True)
    import glob
    m.pop('validation', None)                     # verdicts of s02b_validate.py belong to the segmentation they were made on
    for name in ['labels_classical.npy', 'cells_seg_classical.csv', 'cell_rep_classical.npy', 'cp_tmp.npy', 'labels_cellpose.npy', 'labels_validation.npy'] \
            + [os.path.basename(f) for f in glob.glob(os.path.join(work, 'labels_validation_*.npy'))]:   # left by s02b_cellpose.py for an
        if os.path.exists(os.path.join(work, name)):                                                   # earlier segmentation: no longer valid
            os.remove(os.path.join(work, name))
    tissue2 = np.load(os.path.join(work, 'tissue2.npy'), mmap_mode='r')
    tasks = [(work, k, c, e, erode_n, use_air, pclass, False) for k, c, e in mseg.iter_blocks(shape, cfg['block'], cfg['halo']) if mseg.sample_coarse(tissue2, c, 2).any()]
    reg = mseg.crop_region(cfg, m['shape'])
    if reg is not None:                           # turned crop box: only blocks that hold part of it. The first pass of
        n_all = len(tasks)                        #   peel mode 'erode' keeps every object of these blocks (air spaces at the rim)
        tasks = [t[:7] + (not a.first_pass,) for t in tasks if mseg.region_in_block(reg, t[2])]
        mseg.log(work, f'turned crop box: {len(tasks)} of {n_all} blocks with tissue hold part of it'
                       + ('' if a.first_pass else '; a cell is kept, whole, when its centre point lies inside'))
    nw = mseg.n_workers(cfg, 60, (cfg['block'] + 2 * cfg['halo']) ** 3)
    if erode_n > 0:
        mseg.log(work, f"peel mode erode: no cells within {erode_n:g} voxels of the {'outer surface or an enclosed air space' if use_air else 'outer tissue surface'}"
                       + ('' if pclass == 'all' else f', only where the tissue beneath is {pclass} (elsewhere the surface is segmented as in a normal run)')
                       + '; cells at the new rim are cut and flagged surface_cell')
    elif a.first_pass:
        mseg.log(work, 's02 first pass: standard segmentation to locate enclosed air spaces')
    mseg.log(work, f's02 segment: {len(tasks)} blocks with tissue (core {cfg["block"]}, halo {cfg["halo"]}), {nw} workers, RAM {mseg.total_ram_gb():.0f} GB')
    tnull, treal, ncub = texture_null(work, raw, m, cfg)
    q = np.linspace(0, 1, 201)
    if tnull is None:
        m['texture_null_persistence_q'] = None
        mseg.log(work, f'texture null: only {ncub} cubes of objects-only tissue found (< 5): evidence tier 3 cannot be assigned')
    else:
        m['texture_null_persistence_q'] = np.quantile(tnull, q).tolist(); m['texture_null_cubes'] = ncub; m['texture_null_cells'] = int(len(tnull))
        mseg.log(work, f'texture null from {ncub} dense cubes: {len(tnull)} surrogate cells, persistence median {np.median(tnull):.3f} / 99% {np.quantile(tnull, .99):.3f}; '
                       f'real cells in the same cubes: {len(treal)}, median {np.median(treal):.3f}, share above the surrogate 99%: {(treal > np.quantile(tnull, .99)).mean():.3f}')
    mseg.save_manifest(work, m)
    labels = np.lib.format.open_memmap(os.path.join(work, 'labels.npy'), mode='w+', dtype=np.uint32, shape=shape)
    offset = 0; tabs = []; vols = []; done = 0
    with ProcessPoolExecutor(nw) as ex:
        for k, path, n in ex.map(_block, tasks):          # ordered: stitching order is fixed
            done += 1
            if path is None:
                continue
            d = np.load(path); lab = d['labels']; o = d['origin']
            tgt = labels[o[0]:o[0] + lab.shape[0], o[1]:o[1] + lab.shape[1], o[2]:o[2] + lab.shape[2]]
            put = (lab > 0) & (tgt == 0)
            written = np.bincount(lab[put], minlength=n + 1)[1:]
            tgt[put] = lab[put] + np.uint32(offset)
            tabs.append(pd.DataFrame(dict(label=np.arange(offset + 1, offset + n + 1), block=k,
                                          rep_z=d['rep'][:, 0], rep_y=d['rep'][:, 1], rep_x=d['rep'][:, 2],
                                          n_pieces=d['n_pieces'], seed_snr=d['seed_snr'], lumen_frac=d['lumen_frac'],
                                          lumen_radius=d['lumen_radius'], persistence=d['persistence'],
                                          written_frac=written / np.maximum(d['vol'], 1),
                                          surface_cell=d['surface'], halo_cut=d['halo_cut'])))
            if reg is not None and not a.first_pass:
                tabs[-1]['region_rim'] = d['region_rim']
            vols.append(d['vol']); offset += n
            if done % 20 == 0 or done == len(tasks):
                mseg.log(work, f'  blocks {done}/{len(tasks)}, cells so far {offset}')
    labels.flush(); del labels
    t = pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame()
    # confidence against the noise null measured in s00: p_noise = share of pure-noise cells with a weakest wall at least this high
    npq = np.array(m['null_persistence_q'])
    t['p_noise'] = 1.0 - np.interp(t.persistence.fillna(0).values, npq, np.array(m['null_quantiles']))
    t.loc[t.persistence.isna(), 'p_noise'] = np.nan
    t['confidence'] = 1.0 - t.p_noise
    # stricter reference: the same segmentation on phase-randomised dense tissue of this scan ("texture")
    if m.get('texture_null_persistence_q'):
        t['p_texture'] = 1.0 - np.interp(t.persistence.fillna(0).values, np.array(m['texture_null_persistence_q']), q)
        t.loc[t.persistence.isna(), 'p_texture'] = np.nan
    else:
        t['p_texture'] = np.nan
    # evidence tier: 3 = weakest wall above 99 % of texture cells; 2 = above 99 % of noise cells; 1 = neither
    t['evidence_tier'] = np.select([t.p_texture < 0.01, t.p_noise < 0.01], [3, 2], 1)
    t['has_lumen'] = t.lumen_radius >= 1.0
    t['volume_seg'] = np.concatenate(vols) if vols else []
    # objects too large to be one cell (air cavities, residual false merges): kept in the label volume, flagged, tier 0
    t['oversize'] = (t.volume_seg > cfg['max_cell_volume']) | (t.lumen_radius >= cfg['max_lumen_radius'])
    t.loc[t.oversize, 'evidence_tier'] = 0
    t.to_csv(os.path.join(work, 'cells_seg.csv'), index=False)
    np.save(os.path.join(work, 'cell_rep.npy'), np.vstack([[0, 0, 0], t[['rep_z', 'rep_y', 'rep_x']].values]).astype(np.int32))
    shutil.rmtree(os.path.join(work, 'blocks'), ignore_errors=True)
    m['n_cells'] = int(len(t)); m['peel_applied_in_segmentation'] = dict(mode='erode', n=erode_n, air=use_air, pclass=pclass) if erode_n > 0 else None
    mseg.save_manifest(work, m)
    if use_air:                                   # final pass of erode + air: the air maps of the first pass stay in place
        mseg.log(work, 'air maps kept from the first pass')
    else:
        nair = mseg.write_air_maps(work, shape, t.label.values[t.oversize.values] if len(t) else [], len(t), os.cpu_count() or 1)
        mseg.log(work, f'air maps: {int(t.oversize.sum()) if len(t) else 0} oversize objects, {nair * 8} voxels (air2.npy, depth_air2.npy)')
    mseg.log(work, f'cells {len(t)}; merged from >1 piece {int((t.n_pieces > 1).sum())}; with lumen {int(t.has_lumen.sum())}; '
                   f'seam conflicts (written < 90 %) {int((t.written_frac < 0.9).sum())}; cut by halo {int(t.halo_cut.sum())}; '
                   f'oversize {int(t.oversize.sum())}; evidence tiers 1/2/3: {[int((t.evidence_tier == k).sum()) for k in (1, 2, 3)]}')


if __name__ == '__main__':
    main()
