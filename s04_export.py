#!/usr/bin/env python
"""
s04_export.py - deliverable files.

  labels_full.tif        uint32 BigTIFF, one integer per cell for the whole (cropped) volume
  class_map.tif          uint8: 0 outside tissue, 1 objects-only, 2 transition, 3 walls-resolved
  evidence_tier.tif      uint8: per-cell evidence tier painted into the cell (1, 2, 3; 0 = no cell or oversize object)
  mgx/organXXX[_partY]_labels.tif   16-bit ImageJ TIFF with voxel size, labels renumbered 1..n (MorphoGraphX stacks are
                                     16-bit, so one file holds at most 65535 cells; larger organs are split into parts)
  mgx/organXXX[_partY]_signal.tif   the raw crop of the same region, scaled to 16 bit
  mgx/organXXX[_partY]_cells.csv    local label -> global label and all measurements
  mgx/index.csv

Peeling at export (modes 'layers' and 'depth', see README): the peel setting comes from the configuration and can be
overridden here, so different settings can be exported from one segmentation. Peeled stacks go to their own folder
mgx_<setting>/ (e.g. mgx_layers2_air/); cells.csv and the whole-volume TIFFs always hold all cells.
--peeled-volume also writes labels_<setting>.tif, the whole-volume label TIFF without the peeled cells.

Usage:  python s04_export.py --work WORKDIR [--skip-volumes] [--min-cells 20]
                            [--peel-mode none|layers|depth] [--peel N] [--peel-air | --no-peel-air] [--peeled-volume]
                            [--peel-class all|objects_only|unresolved] [--peel-max-tier K]
                            [--drop-dark-cells | --no-drop-dark-cells]
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, tifffile
from concurrent.futures import ProcessPoolExecutor
import mseg

MAX_LABELS = 60000


def _part(args):
    work, name, idfile, bbox, outdir, mask_signal = args
    raw, m, cfg = mseg.raw_view(work); vs = float(cfg['voxel_size_um'])
    ids = np.load(idfile); os.remove(idfile)
    lab = np.asarray(np.load(os.path.join(work, 'labels.npy'), mmap_mode='r')[bbox])
    lut = np.zeros(int(m['n_cells']) + 1, np.uint16); lut[ids] = np.arange(1, len(ids) + 1)
    out = lut[lab]; del lab
    sig = np.asarray(raw[bbox]).astype(np.uint16) * 257
    if mask_signal is not None:                 # show only this organ: black beyond `mask_signal` voxels from its cells
        from scipy import ndimage as ndi
        keep = out > 0
        if mask_signal > 0:
            keep = ndi.binary_dilation(keep, iterations=int(mask_signal))
        sig[~keep] = 0
    meta = dict(spacing=vs, unit='um', axes='ZYX')
    for arr, suffix in ((out, 'labels'), (sig, 'signal')):
        path = os.path.join(outdir, f'{name}_{suffix}.tif')
        if arr.nbytes < 3.9e9:
            tifffile.imwrite(path, arr, imagej=True, resolution=(1.0 / vs, 1.0 / vs), metadata=meta)
        else:                                   # classic ImageJ TIFF cannot exceed 4 GB
            tifffile.imwrite(path, arr, bigtiff=True, resolution=(1.0 / vs, 1.0 / vs), metadata=meta)
    return name, len(ids), [int(s.start) for s in bbox], list(out.shape)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True)
    ap.add_argument('--skip-volumes', action='store_true'); ap.add_argument('--min-cells', type=int, default=20)
    ap.add_argument('--mask-signal', type=int, nargs='?', const=3, default=None,
                    help='signal stacks show only the organ itself: black beyond N voxels (default 3) from its cells')
    ap.add_argument('--peel-mode', choices=mseg.PEEL_MODES); ap.add_argument('--peel', type=float)
    ap.add_argument('--peel-air', action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument('--peeled-volume', action='store_true')
    ap.add_argument('--drop-dark-cells', action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument('--peel-class', choices=mseg.PEEL_CLASSES); ap.add_argument('--peel-max-tier', type=int, choices=(0, 1, 2, 3))
    a = ap.parse_args(); work = a.work
    raw, m, cfg = mseg.raw_view(work); shape = raw.shape
    mode = a.peel_mode or cfg['peel_mode']; pn = float(a.peel if a.peel is not None else cfg['peel_n'])
    air = bool(cfg['peel_air'] if a.peel_air is None else a.peel_air)
    if mode == 'erode':
        if cfg['peel_mode'] != 'erode':
            raise SystemExit("peel mode 'erode' acts during segmentation: start from s00_calibrate.py (or run_all.sh) with --peel-mode erode in a new work folder")
        mode = 'none'                           # nothing more to remove at export: the segmentation is already eroded
    if mode != 'none' and not pn > 0:
        raise SystemExit(f"peel mode '{mode}' needs --peel N with N > 0")
    if mode == 'none' and cfg['peel_mode'] == 'erode' and a.peel_class is None and a.peel_max_tier is None:
        pclass, mtier = 'all', 0                # the configured class restriction was already applied by the erosion
    else:
        pclass = a.peel_class or cfg['peel_class']; mtier = int(cfg['peel_max_tier'] if a.peel_max_tier is None else a.peel_max_tier)
    nodark = bool(cfg['drop_dark_cells'] if a.drop_dark_cells is None else a.drop_dark_cells)
    tag = mseg.peel_tag(mode, pn, air, pclass, mtier, nodark); outdir = os.path.join(work, 'mgx' + ('_' + tag if tag else ''))
    t = mseg.read_cells(work); n_over = int(t.oversize.sum()); t = t[~t.oversize]      # oversize objects are not exported as cells
    onames = {}
    if 'organ_name' in t.columns:               # manual organs (s06 --write-cells): own folder, named stacks, no stack for `other`
        onames = {int(k): str(v) for k, v in zip(t.organ, t.organ_name) if k and isinstance(v, str) and v}
        outdir = os.path.join(work, 'mgx_organs' + ('_' + tag if tag else ''))
    if tag:
        if pclass != 'all' and 'wall_class_beneath' not in t:
            raise SystemExit('--peel-class needs the column wall_class_beneath: re-run s01_masks.py and s03_measure.py with this code version')
        keep = mseg.peel_keep(t, mode, pn, air, pclass, mtier); n0 = len(t)
        if nodark:
            if 'dark_cell' not in t:
                raise SystemExit('--drop-dark-cells needs the column dark_cell: re-run s03_measure.py with this code version')
            mseg.log(work, f's04: {int((t.dark_cell.values & keep).sum())} dark cells left out (of {int(t.dark_cell.sum())} flagged; the rest fall under the peel setting)')
            keep &= ~t.dark_cell.values
        by_cls = '; '.join(f'{k}: {int((~keep[t.wall_class.values == k]).sum())} of {int((t.wall_class.values == k).sum())}' for k in sorted(t.wall_class.unique()))
        t = t[keep]
        mseg.log(work, f's04 peel {tag}: {n0 - len(t)} of {n0} cells removed ({by_cls}); output folder {os.path.basename(outdir)}/')
    os.makedirs(outdir, exist_ok=True)
    tasks = []; rows = []; n_other = 0; meta = {}
    for organ, g in t.groupby('organ'):
        if organ == 0 or len(g) < a.min_cells:
            continue
        oname = onames.get(int(organ), '')
        if oname == 'other' or oname.startswith('other/'):
            n_other += len(g); continue
        k = int(np.ceil(len(g) / MAX_LABELS))
        if k > 1:                               # split along the longest axis of the organ, whole cells, equal counts
            ext = [g[f'bbox_{ax}1'].max() - g[f'bbox_{ax}0'].min() for ax in 'zyx']; ax = 'zyx'[int(np.argmax(ext))]
            part = pd.qcut(g[f'centroid_{ax}'], k, labels=False)
        else:
            part = pd.Series(0, index=g.index)
        for pi, gp in g.groupby(part):
            name = f'organ{int(organ):03d}' + ('_' + ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in oname) if oname else '') + (f'_part{int(pi) + 1}' if k > 1 else '')
            meta[name] = (int(organ), oname)
            bbox = tuple(slice(max(int(gp[f'bbox_{ax}0'].min()) - 2, 0), min(int(gp[f'bbox_{ax}1'].max()) + 2, shape[i])) for i, ax in enumerate('zyx'))
            idfile = os.path.join(outdir, name + '_ids.npy'); np.save(idfile, gp.label.values.astype(np.int64))
            gp = gp.copy(); gp.insert(0, 'mgx_label', np.arange(1, len(gp) + 1))
            gp.to_csv(os.path.join(outdir, name + '_cells.csv'), index=False)
            tasks.append((work, name, idfile, bbox, outdir, a.mask_signal))
    vox = [int(np.prod([s.stop - s.start for s in tk[3]])) for tk in tasks]
    nw = mseg.n_workers(cfg, 8, max(vox) if vox else 1)
    mseg.log(work, f's04 export: {len(tasks)} MorphoGraphX stacks in {os.path.basename(outdir)}/ ({n_over} oversize objects left out'
                   + (f'; manual organs, {n_other} cells of `other` not exported' if onames else '') + f'), {nw} workers, voxel size {cfg["voxel_size_um"]} um'
                   + (' (NOT CALIBRATED: 1.0 means voxel units)' if float(cfg['voxel_size_um']) == 1.0 else ''))
    with ProcessPoolExecutor(nw) as ex:
        for name, n, origin, shp in ex.map(_part, tasks):
            rows.append(dict(stack=name, organ=meta[name][0], organ_name=meta[name][1], n_cells=n, origin_z=origin[0], origin_y=origin[1], origin_x=origin[2], size_z=shp[0], size_y=shp[1], size_x=shp[2]))
    pd.DataFrame(rows).to_csv(os.path.join(outdir, 'index.csv'), index=False)
    labels = np.load(os.path.join(work, 'labels.npy'), mmap_mode='r')
    if a.peeled_volume and tag:                 # whole-volume labels without the peeled cells (oversize objects removed too)
        klut = np.zeros(int(m['n_cells']) + 1, np.uint32); klut[t.label.values] = t.label.values
        def kept_planes():
            for z in range(shape[0]):
                yield klut[np.asarray(labels[z])]
        tifffile.imwrite(os.path.join(work, f'labels_{tag}.tif'), kept_planes(), shape=shape, dtype=np.uint32, bigtiff=True)
        mseg.log(work, f'wrote labels_{tag}.tif')
    if a.skip_volumes:
        return
    tifffile.imwrite(os.path.join(work, 'labels_full.tif'), labels, bigtiff=True)
    tissue2 = np.load(os.path.join(work, 'tissue2.npy'), mmap_mode='r'); resp4 = np.load(os.path.join(work, 'resp4.npy'), mmap_mode='r')
    t0, t1 = cfg['class_thresholds']
    yi2 = np.minimum(np.arange(shape[1]) // 2, tissue2.shape[1] - 1); xi2 = np.minimum(np.arange(shape[2]) // 2, tissue2.shape[2] - 1)
    yi4 = np.minimum(np.arange(shape[1]) // 4, resp4.shape[1] - 1); xi4 = np.minimum(np.arange(shape[2]) // 4, resp4.shape[2] - 1)
    def class_planes():
        for z in range(shape[0]):
            tis = np.asarray(tissue2[min(z // 2, tissue2.shape[0] - 1)])[np.ix_(yi2, xi2)] > 0
            cls = (np.digitize(np.asarray(resp4[min(z // 4, resp4.shape[0] - 1)]), [t0, t1]) + 1).astype(np.uint8)[np.ix_(yi4, xi4)]
            yield np.where(tis, cls, 0).astype(np.uint8)
    tifffile.imwrite(os.path.join(work, 'class_map.tif'), class_planes(), shape=shape, dtype=np.uint8, bigtiff=True)
    full = pd.read_csv(os.path.join(work, 'cells.csv'), usecols=['label', 'evidence_tier'])
    clut = np.zeros(int(m['n_cells']) + 1, np.uint8); clut[full.label.values] = full.evidence_tier.values.astype(np.uint8)
    def tier_planes():
        for z in range(shape[0]):
            yield clut[np.asarray(labels[z])]
    tifffile.imwrite(os.path.join(work, 'evidence_tier.tif'), tier_planes(), shape=shape, dtype=np.uint8, bigtiff=True)
    mseg.log(work, 'wrote labels_full.tif, class_map.tif, evidence_tier.tif')


if __name__ == '__main__':
    main()
