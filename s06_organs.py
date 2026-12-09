#!/usr/bin/env python
"""
s06_organs.py - manual, anatomically meaningful organ selection (replaces the automatic geometric split for analysis).

  prepare  writes a small "selection kit" folder: quarter-resolution overview of the scan and the maps the napari
           tool needs. The folder can be copied to another computer.
  (then)   python organs_napari.py KIT     -> paint a stroke inside each organ, name it, grow, save
  apply    grows the saved strokes into organs and gives every cell of the run an organ name (whole cells).
           Strokes are stored in scan coordinates, so `apply` can be repeated after a new segmentation run.

`prepare` needs only the masks (s00, s01), so organs can be marked BEFORE the segmentation
(bash run_all.sh ... --stop-after-masks, mark, then bash run_all.sh ... --organs KITDIR), or after it.

Usage:  python s06_organs.py prepare --work WORKDIR [--kit KITDIR]
        python s06_organs.py apply   --work WORKDIR [--kit KITDIR] [--write-cells]
Writes (apply): KIT/organ_manual4.npy, KIT/organs_manual.csv (label, organ_id, organ_name), KIT/organs_manual_summary.csv
--write-cells also puts the manual organs into WORKDIR/cells.csv: column `organ` becomes the manual organ number,
`organ_name` its name, and the automatic number is kept as `organ_auto`. Export (s04) and QC (s05) then work per
manual organ; the organ named `other` gets no MorphoGraphX stack.
"""
import argparse, os, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import mseg, mregion


def tissue4(work):
    """Tissue mask of the run at quarter resolution."""
    t2 = np.load(os.path.join(work, 'tissue2.npy')); pad = [(0, s % 2) for s in t2.shape]
    return np.pad(t2, pad).reshape(-(-t2.shape[0] // 2), 2, -(-t2.shape[1] // 2), 2, -(-t2.shape[2] // 2), 2).max(axis=(1, 3, 5)).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['prepare', 'apply'])
    ap.add_argument('--work', required=True); ap.add_argument('--kit'); ap.add_argument('--write-cells', action='store_true')
    a = ap.parse_args(); work = a.work; kit = a.kit or os.path.join(work, 'organs'); os.makedirs(kit, exist_ok=True)
    if a.cmd == 'prepare':
        raw, m, cfg = mseg.raw_view(work); shape = raw.shape
        s4 = tuple(-(-s // 4) for s in shape); ov = np.zeros(s4, np.uint8)
        for z0 in range(0, shape[0], 64):
            blk = mregion.pool_mean4(np.ascontiguousarray(raw[z0:z0 + 64])); ov[z0 // 4:z0 // 4 + blk.shape[0]] = np.round(blk).astype(np.uint8)
        np.save(os.path.join(kit, 'overview4.npy'), ov)
        np.save(os.path.join(kit, 'tissue4.npy'), tissue4(work))
        for f in ('depth4_smooth.npy', 'organ4.npy'):
            shutil.copy(os.path.join(work, f), os.path.join(kit, f))
        print(f'selection kit written to {kit} (overview {ov.shape}); next: python organs_napari.py {kit}')
        return
    t4 = np.load(os.path.join(kit, 'tissue4.npy')); d4 = np.load(os.path.join(kit, 'depth4_smooth.npy'))
    strokes, names = mregion.load_strokes(kit, t4.shape)
    if not strokes.any():
        raise SystemExit(f'no strokes found in {kit}: run organs_napari.py first')
    now = tissue4(work)
    if now.shape != t4.shape or (now != t4).any():
        diff = 'another size' if now.shape != t4.shape else f'{100 * float((now != t4).mean()):.3f} % of the voxels differ'
        raise SystemExit(f'the tissue mask in {work} is not the one the organs were marked on ({diff}): the run settings or the scan changed.\n'
                         f'Run  python s06_organs.py prepare --work {work} --kit {kit}  (your strokes are kept), check the organs in organs_napari.py, then apply again.')
    if not os.path.exists(os.path.join(work, 'cell_rep.npy')):
        raise SystemExit(f'no cells in {work} yet: run the segmentation first (bash run_all.sh SCAN {work} ... --organs {kit})')
    org = mregion.grow_organs(strokes, t4, d4); np.save(os.path.join(kit, 'organ_manual4.npy'), org)
    rep = np.load(os.path.join(work, 'cell_rep.npy')); ids = mregion.assign_cells(org, rep)
    t = mseg.read_cells(work)
    t['organ_id'] = ids[t.label.values]; t['organ_name'] = t.organ_id.map(lambda k: names.get(int(k), f'organ_{int(k)}') if k else '')
    t[['label', 'organ_id', 'organ_name']].to_csv(os.path.join(kit, 'organs_manual.csv'), index=False)
    g = t[(t.organ_id > 0) & ~t.oversize].groupby(['organ_id', 'organ_name']).agg(
        n_cells=('label', 'size'), median_volume=('volume_vox', 'median'), share_objects_only=('wall_class', lambda s: (s == 'objects_only').mean()),
        share_walls_resolved=('wall_class', lambda s: (s == 'walls_resolved').mean()), max_depth=('depth', 'max'), cut_by_stack_edge=('edge_cut', 'sum')).reset_index()
    g.to_csv(os.path.join(kit, 'organs_manual_summary.csv'), index=False)
    mseg.log(work, f's06 organs: {len(g)} manual organs from {kit}; cells assigned {int((t.organ_id > 0).sum())} of {len(t)}\n' + g.round(3).to_string(index=False))
    if a.write_cells:
        p = os.path.join(work, 'cells.csv'); c = pd.read_csv(p, low_memory=False)
        if 'organ_auto' not in c:
            c.insert(c.columns.get_loc('organ') + 1, 'organ_auto', c['organ'])
        c['organ'] = ids[c.label.values]
        nm = c.organ.map(lambda k: names.get(int(k), f'organ_{int(k)}') if k else '')
        if 'organ_name' in c:
            c['organ_name'] = nm
        else:
            c.insert(c.columns.get_loc('organ') + 1, 'organ_name', nm)
        c.to_csv(p, index=False)
        mseg.log(work, 's06 organs: cells.csv now carries the manual organs (organ, organ_name; automatic number kept in organ_auto)')


if __name__ == '__main__':
    main()
