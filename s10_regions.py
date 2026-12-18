#!/usr/bin/env python
"""
s10_regions.py - cut a named region of interest out of a finished run, for analysis by others.

A region is a box in voxels of the scan (the numbers crop_napari.py shows). Every cell whose centroid lies in the box
belongs to the region, as a whole cell: nothing is cut at the box. Regions are defined after the segmentation and
do not change the run; they may overlap.

Hand corrections are used where they exist: if a clean-up package of the run (WORK/proofread/NAME) holds corrected
labels that were imported (s07_proofread.py import), the cells that were split, merged, redrawn or deleted there are
taken from the package, all other cells from the run. --auto-only ignores the packages.

A turned box of the crop tool works too. Either give the numbers of its panel: the straight box around it as --box,
the angle as --turn and the two sides as --turn-size (the panel line "414 x 189 voxels" is --turn-size 414,189); the
turned box is then centred in the straight one. Or save the box in the crop tool and give that file as --crop-file,
which is exact to the hundredth of a voxel.

Usage:  python s10_regions.py --work WORKDIR --name NAME --box z0:z1,y0:y1,x0:x1
                              [--turn DEGREES --turn-size A,B [--turn-axis 0]] | [--crop-file CROP.json in place of --box]
                              [--out DIR] [--pad 2] [--auto-only] [--scan FILE] [--no-signal]
Writes WORKDIR/regions/NAME/:
  NAME_cells.csv     one row per cell: the columns of cells.csv (see COLUMNS.md) plus local_label, region, source,
                     package, excluded
  NAME_labels.tif    16-bit label stack of the region's cells, numbered 1..n as in local_label (MorphoGraphX, Fiji, napari)
  NAME_signal.tif    the scan in the same box, 16 bit (8-bit value v stored as v * 257; v = value // 257)
  region.json        the box, the rule, counts, where the stacks sit in the scan
  README.md, COLUMNS.md
and WORKDIR/regions/index.csv (one row per region) and cells_all_regions.csv (all region tables in one).
Needs numpy, pandas and tifffile only.
"""
import argparse, json, os, shutil, sys, time, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = ('edge_cut', 'measure_halo_cut', 'surface_cell', 'halo_cut', 'has_lumen', 'near_surface', 'oversize', 'dark_cell', 'region_rim')
# columns a corrected cell brings from its package (cells_corrected.csv): same meaning as in cells.csv
FROM_PKG = ['volume_vox', 'eq_diameter', 'axis_major', 'axis_mid', 'axis_minor', 'elongation', 'major_dir_z', 'major_dir_y', 'major_dir_x',
            'surface_area', 'sphericity', 'n_neighbours', 'contact_area_faces', 'depth', 'layer', 'surface_cell', 'wall_response', 'wall_class',
            'bright_share', 'mean_z', 'dark_cell', 'oversize', 'evidence_tier', 'persistence', 'n_pieces']


def parse_box(text, shape):
    out = []
    for part, n in zip(text.split(','), shape):
        a, b = part.split(':'); a = int(a) if a else 0; b = int(b) if b else n
        if not 0 <= a < b <= n:
            raise SystemExit(f'box {text}: {part} does not fit an axis of {n} voxels')
        out.append((a, b))
    if len(out) != 3:
        raise SystemExit(f'box {text}: expected z0:z1,y0:y1,x0:x1')
    return out


def rect_corners(centre, size, angle):
    """As in crop_napari.py: corners (4, 2) of a rectangle in a plane (lower axis, higher axis); `size` = (side along
    the lower axis, side along the higher axis) before it is turned by `angle` degrees about its centre."""
    t = np.deg2rad(angle); u = np.array([np.cos(t), np.sin(t)]); w = np.array([-np.sin(t), np.cos(t)])
    a, b = size[0] / 2.0, size[1] / 2.0; c = np.asarray(centre, float)
    return np.array([c - a * u - b * w, c - a * u + b * w, c + a * u + b * w, c + a * u - b * w])


def in_outline(poly, p, q):
    """Points (p, q) inside a convex outline (n, 2)? A voxel's centre lies at its whole number."""
    poly = np.asarray(poly, float); p = np.asarray(p, float); q = np.asarray(q, float)
    sign = None; ok = np.ones(len(p), bool)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        cr = (b[0] - a[0]) * (q - a[1]) - (b[1] - a[1]) * (p - a[0])
        if sign is None:
            c = poly.mean(0); sign = np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        ok &= (cr * sign >= 0)
    return ok


def truth(s):
    return s.map(lambda v: str(v).strip().lower() == 'true')


def open_stack(path):
    import tifffile
    try:
        return tifffile.memmap(path, mode='r')
    except Exception:
        return tifffile.imread(path)


def write16(path, arr, vs):
    import tifffile
    tifffile.imwrite(path, np.ascontiguousarray(arr).astype(np.uint16), imagej=True, resolution=(1.0 / vs, 1.0 / vs),
                     metadata=dict(spacing=vs, unit='um', axes='ZYX'))


def corrected_packages(work, off):
    """Clean-up packages of the run that hold imported corrections. Positions are returned in voxels of the scan."""
    out = []
    for d in sorted(glob.glob(os.path.join(work, 'proofread', '*', ''))):
        lc = os.path.join(d, 'labels_corrected.tif'); cc = os.path.join(d, 'cells_corrected.csv'); name = os.path.basename(os.path.dirname(d))
        if not os.path.exists(lc):
            continue
        if not os.path.exists(cc) or os.path.getmtime(cc) < os.path.getmtime(lc) - 1:
            raise SystemExit(f'{d} holds corrected labels that were not imported (or were saved again since):\n'
                             f'  python {os.path.join(HERE, "s07_proofread.py")} import --pkg {d.rstrip(os.sep)}\n'
                             f'then repeat this command, or add --auto-only to use the automatic cells only')
        meta = json.load(open(os.path.join(d, 'meta.json'))); c = pd.read_csv(cc, low_memory=False); a = pd.read_csv(os.path.join(d, 'cells_auto.csv'), low_memory=False)
        for t in (c, a):
            for col in ('in_region', 'edited', 'excluded', 'surface_cell', 'dark_cell', 'oversize'):
                if col in t:
                    t[col] = truth(t[col])
        out.append(dict(name=name, dir=d, origin=np.array(meta['origin_zyx']) + off, shape=tuple(meta['shape']), corr=c, auto=a))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--work', required=True); ap.add_argument('--name', required=True); ap.add_argument('--box')
    ap.add_argument('--turn', type=float); ap.add_argument('--turn-size'); ap.add_argument('--turn-axis', type=int, default=0, choices=(0, 1, 2))
    ap.add_argument('--crop-file')
    ap.add_argument('--out'); ap.add_argument('--pad', type=int, default=2); ap.add_argument('--auto-only', action='store_true')
    ap.add_argument('--scan'); ap.add_argument('--no-signal', action='store_true')
    a = ap.parse_args(); work = a.work; name = a.name
    if not name.replace('_', '').replace('-', '').replace('.', '').isalnum():
        raise SystemExit('--name: letters, digits, _ - . only (it becomes a folder and file name)')
    cfg = json.load(open(os.path.join(work, 'config_used.json'))); m = json.load(open(os.path.join(work, 'manifest.json')))
    full = tuple(m['shape']); turned = None
    if a.crop_file:                                   # a box saved by the crop tool, straight or turned
        cj = json.load(open(a.crop_file)); a.box = cj['crop']
        if cj.get('crop_region'):
            turned = dict(axis=int(cj['crop_region']['axis']), polygon=np.asarray(cj['crop_region']['polygon'], float),
                          angle=cj['crop_region'].get('angle'), size=cj['crop_region'].get('size'))
    if not a.box:
        raise SystemExit('give the box: --box z0:z1,y0:y1,x0:x1 or --crop-file FILE')
    box = parse_box(a.box, full)
    if a.turn is not None or a.turn_size:
        if a.turn is None or not a.turn_size or a.crop_file:
            raise SystemExit('a turned box needs --turn DEGREES and --turn-size A,B together (the two sides in the crop tool panel), without --crop-file')
        size = [float(v) for v in a.turn_size.replace('x', ',').split(',')]; ax = a.turn_axis; rc = [i for i in range(3) if i != ax]
        centre = [(box[i][0] + box[i][1]) / 2.0 - 0.5 for i in rc]             # the turned box is centred in the straight one
        turned = dict(axis=ax, polygon=rect_corners(centre, size, a.turn), angle=a.turn, size=size)
        ext = turned['polygon'].max(0) - turned['polygon'].min(0); have = [box[i][1] - box[i][0] for i in rc]
        if max(abs(ext[0] - have[0]), abs(ext[1] - have[1])) > 3:
            raise SystemExit(f'--turn {a.turn} with --turn-size {a.turn_size} gives a straight box of {ext[0]:.0f} x {ext[1]:.0f} voxels around it, but --box is '
                             f'{have[0]} x {have[1]} there: check the numbers (sides in the order of the crop tool panel) and --turn-axis')
    wb = parse_box(cfg['crop'], full) if cfg.get('crop') else [(0, n) for n in full]       # the box the run worked on
    off = np.array([b[0] for b in wb]); wshape = tuple(b[1] - b[0] for b in wb); vs = float(cfg.get('voxel_size_um', 1.0))
    t = pd.read_csv(os.path.join(work, 'cells.csv'), low_memory=False); t = t[t.volume_vox.notna()].copy()
    for c in FLAGS:
        if c in t:
            t[c] = truth(t[c])
    n_run = int(m['n_cells'])
    def inside(z, y, x):
        ok = np.asarray((z >= box[0][0]) & (z < box[0][1]) & (y >= box[1][0]) & (y < box[1][1]) & (x >= box[2][0]) & (x < box[2][1]))
        if turned is not None:                        # also inside the turned outline, in the plane it was turned in
            co = [np.asarray(z, float), np.asarray(y, float), np.asarray(x, float)]; rc = [i for i in range(3) if i != turned['axis']]
            ok = ok & in_outline(turned['polygon'], co[rc[0]], co[rc[1]])
        return ok
    what = f'box {a.box}' if turned is None else (f"turned box: {turned['size'][0]:.0f} x {turned['size'][1]:.0f} voxels in the {'-'.join('zyx'[i] for i in range(3) if i != turned['axis'])} plane, "
                                                   f"turned by {turned['angle']} degrees, {'zyx'[turned['axis']]} {box[turned['axis']][0]}:{box[turned['axis']][1]}; straight box around it {a.box}")
    t['source'] = 'automatic'; t['package'] = ''; t['excluded'] = False
    # ---- hand corrections: automatic cells that no longer exist as they were are replaced by the corrected ones
    pk = [] if a.auto_only else corrected_packages(work, off)
    gone = set(); extra = []; new_id = n_run
    for p in pk:
        c, ca = p['corr'], p['auto']
        sel_auto = set(ca.label[ca.in_region].astype(int))                    # the package's own cells (its organ)
        kept = c[~c.edited & c.label.notna()]
        gone |= sel_auto - set(kept.label.astype(int))
        ex = set(kept.label[kept.excluded].astype(int)) if 'excluded' in kept else set()
        t.loc[t.label.isin(sel_auto), 'package'] = p['name']; t.loc[t.label.isin(ex), 'excluded'] = True
        e = c[c.edited & c.in_region].copy()
        if len(e):
            organ = int(ca.organ[ca.in_region].mode().iloc[0]) if 'organ' in ca and ca.in_region.any() else 0
            r = pd.DataFrame({k: e[k].values for k in FROM_PKG if k in e})
            for i, ax in enumerate('zyx'):
                r[f'centroid_{ax}_stack'] = e['c' + ax].values + p['origin'][i]; r[f'centroid_{ax}'] = r[f'centroid_{ax}_stack'] - off[i]
            r['organ'] = organ; r['source'] = 'corrected'; r['package'] = p['name']; r['excluded'] = e.excluded.values if 'excluded' in e else False
            r['_pkg'] = len(extra); r['_local'] = e.local_label.values.astype(int)
            r['label'] = np.arange(new_id + 1, new_id + 1 + len(e)); new_id += len(e)
            extra.append((p, r))
    auto_sel = t[inside(t.centroid_z_stack, t.centroid_y_stack, t.centroid_x_stack) & ~t.label.isin(gone)].copy()
    corr_sel = [(p, r[inside(r.centroid_z_stack, r.centroid_y_stack, r.centroid_x_stack)].copy()) for p, r in extra]
    corr_sel = [(p, r) for p, r in corr_sel if len(r)]
    n_corr = sum(len(r) for _, r in corr_sel)
    if len(auto_sel) + n_corr == 0:
        raise SystemExit(f'no cell has its centroid in the {what}: check the numbers (z, y, x in voxels of the scan)')
    if len(auto_sel) + n_corr > 65535:
        raise SystemExit(f'{len(auto_sel) + n_corr} cells: more than a 16-bit label stack holds; use a smaller box')
    # ---- the stack box: around every selected cell, so that no cell is cut (scan coordinates)
    lo = np.array([auto_sel[f'bbox_{ax}0'].min() + off[i] if len(auto_sel) else 10 ** 9 for i, ax in enumerate('zyx')], float)
    hi = np.array([auto_sel[f'bbox_{ax}1'].max() + off[i] if len(auto_sel) else -1 for i, ax in enumerate('zyx')], float)
    corr_lab = {}
    for p, r in corr_sel:                                                     # corrected cells: their voxels come from the package
        lab = open_stack(os.path.join(p['dir'], 'labels_corrected.tif')); corr_lab[p['name']] = lab
        ids = r._local.values; lut = np.zeros(int(lab.max()) + 1, bool); lut[ids] = True
        zz = np.flatnonzero([lut[np.asarray(pl)].any() for pl in lab])        # slices that hold a selected corrected cell
        sub = lut[np.asarray(lab[zz.min():zz.max() + 1])]; yy = np.flatnonzero(sub.any(axis=(0, 2))); xx = np.flatnonzero(sub.any(axis=(0, 1)))
        lo = np.minimum(lo, np.array([zz.min(), yy.min(), xx.min()]) + p['origin']); hi = np.maximum(hi, np.array([zz.max(), yy.max(), xx.max()]) + 1 + p['origin'])
    sb = [(int(max(l - a.pad, w0, 0)), int(min(h + a.pad, w1))) for l, h, (w0, w1) in zip(lo, hi, wb)]
    sl_w = tuple(slice(s0 - o, s1 - o) for (s0, s1), o in zip(sb, off))       # the same box in the run's volume
    glob_lab = np.asarray(np.load(os.path.join(work, 'labels.npy'), mmap_mode='r')[sl_w]).astype(np.int64)
    keep = np.zeros(max(n_run, int(glob_lab.max())) + 1, bool); keep[auto_sel.label.values.astype(int)] = True
    lab = np.where(keep[glob_lab], glob_lab, 0); del glob_lab
    for p, r in corr_sel:
        cl = corr_lab[p['name']]
        ov = [(max(s0, int(o)), min(s1, int(o) + n)) for (s0, s1), o, n in zip(sb, p['origin'], p['shape'])]
        if any(b <= a_ for a_, b in ov):
            continue
        part = np.asarray(cl[tuple(slice(a_ - int(o), b - int(o)) for (a_, b), o in zip(ov, p['origin']))]).astype(np.int64)
        lut = np.zeros(int(part.max()) + 1, np.int64); ok = r._local.values <= part.max()
        lut[r._local.values[ok]] = r.label.values[ok]; new = lut[part]
        tgt = lab[tuple(slice(a_ - s0, b - s0) for (a_, b), (s0, _) in zip(ov, sb))]
        tgt[new > 0] = new[new > 0]
    # ---- one table, local numbers 1..n in the order of the label values
    rows = pd.concat([auto_sel] + [r.drop(columns=['_pkg', '_local']) for _, r in corr_sel], ignore_index=True)
    uniq, inv = np.unique(lab, return_inverse=True); local = inv.reshape(lab.shape)
    if uniq[0] != 0:
        uniq = np.r_[0, uniq]; local = local + 1
    rows = rows.set_index('label').reindex(uniq[1:]).reset_index()
    missing = rows.source.isna()
    if missing.any():
        raise SystemExit(f'internal error: {int(missing.sum())} labels of the stack have no table row')
    vox = np.bincount(local.ravel(), minlength=len(uniq))[1:]
    if not len(uniq) - 1 == len(auto_sel) + n_corr:
        lost = len(auto_sel) + n_corr - (len(uniq) - 1)
        print(f'note: {lost} selected cells have no voxels in the label volume and are left out', flush=True)
    rows.insert(0, 'local_label', np.arange(1, len(uniq))); rows.insert(1, 'region', name)
    # corrected cells: bounding box from the stack; every cell: check that the stack holds the whole cell
    nz = np.nonzero(local); li = local[nz]
    for i, ax in enumerate('zyx'):
        mn = np.full(len(uniq), 10 ** 9); mx = np.full(len(uniq), -1); np.minimum.at(mn, li, nz[i]); np.maximum.at(mx, li, nz[i])
        isc = (rows.source == 'corrected').values
        rows.loc[isc, f'bbox_{ax}0'] = mn[1:][isc] + sb[i][0] - off[i]; rows.loc[isc, f'bbox_{ax}1'] = mx[1:][isc] + 1 + sb[i][0] - off[i]
    rows['voxels_in_stack'] = vox
    whole = int((rows.voxels_in_stack == rows.volume_vox).sum())
    # ---- write
    out = a.out or os.path.join(work, 'regions', name); os.makedirs(out, exist_ok=True)
    write16(os.path.join(out, f'{name}_labels.tif'), local, vs)
    signal = 'not written'
    if not a.no_signal:
        scan = a.scan or m['input']
        if not os.path.exists(scan):
            print(f'scan {scan} not found: no signal stack written (give --scan FILE to add it)', flush=True); signal = 'not written: scan not found'
        else:
            raw = open_stack(scan)
            if tuple(raw.shape) != full:
                raise SystemExit(f'{scan} has shape {tuple(raw.shape)}, the run was made on {full}')
            if raw.dtype != np.uint8:
                raise SystemExit(f'signal stacks are written from 8-bit scans only (this scan is {raw.dtype})')
            write16(os.path.join(out, f'{name}_signal.tif'), np.asarray(raw[tuple(slice(s0, s1) for s0, s1 in sb)]).astype(np.uint16) * 257, vs)
            signal = f'{name}_signal.tif'
    front = ['local_label', 'region', 'label', 'source', 'package', 'excluded']
    rows = rows[front + [c for c in rows.columns if c not in front]]
    rows.to_csv(os.path.join(out, f'{name}_cells.csv'), index=False)
    flag = lambda c: int(rows[c].eq(True).sum()) if c in rows else 0
    info = dict(region=name, box_zyx=a.box, turned=None if turned is None else dict(axis=turned['axis'], angle=turned['angle'], size=turned['size'], polygon=np.round(turned['polygon'], 2).tolist()),
                rule='cells whose centroid lies in the box; whole cells', run=os.path.abspath(work), scan=m['input'],
                cells=int(len(rows)), cells_automatic=int((rows.source == 'automatic').sum()), cells_corrected=int((rows.source == 'corrected').sum()),
                packages_with_corrections=[p['name'] for p in pk], stack_origin_zyx_in_scan=[s[0] for s in sb], stack_shape_zyx=list(local.shape),
                voxel_size_um=vs, oversize=flag('oversize'), dark_cell=flag('dark_cell'), edge_cut=flag('edge_cut'), region_rim=flag('region_rim'),
                excluded=flag('excluded'), evidence_tier={('none' if pd.isna(k) else str(int(k))): int(v) for k, v in rows.evidence_tier.value_counts(dropna=False).sort_index().items()},
                cells_whole_in_stack=whole, signal=signal, made=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(info, open(os.path.join(out, 'region.json'), 'w'), indent=1)
    if os.path.exists(os.path.join(HERE, 'COLUMNS.md')):
        shutil.copy(os.path.join(HERE, 'COLUMNS.md'), os.path.join(out, 'COLUMNS.md'))
    unit = 'voxels (the voxel size of the scan is not set)' if vs == 1.0 else f'voxels of {vs} micrometres'
    open(os.path.join(out, 'README.md'), 'w').write(f"""# Region {name}

Cells of the region `{name}`, cut out of a finished segmentation run for analysis.

- **Box** (z, y, x in voxels of the scan): {('`' + a.box + '`') if turned is None else what}
- **Rule:** every cell whose centroid lies in the box belongs to the region, as a whole cell. Nothing is cut at the box,
  so cells stick out of it at the sides.
- **Cells:** {info['cells']} ({info['cells_automatic']} automatic, {info['cells_corrected']} corrected by hand)
- **Lengths:** {unit}

## Files

| File | What it is |
|---|---|
| `{name}_cells.csv` | One row per cell with all measurements; columns are explained in `COLUMNS.md` |
| `{name}_labels.tif` | 16-bit label stack; the value of a voxel is the cell's `local_label` in the table, 0 = no cell of this region |
| `{name}_signal.tif` | The scan in the same box, 16 bit. Original grey value = value // 257 |
| `region.json` | The box, counts, and where the stacks sit in the scan |

The two stacks have the same size ({local.shape[0]} x {local.shape[1]} x {local.shape[2]} voxels, z y x) and open together in MorphoGraphX
(signal as Main, labels as Work), Fiji or napari. Their corner lies at z {sb[0][0]}, y {sb[1][0]}, x {sb[2][0]} of the scan.

## Before analysing

- Leave out rows with `oversize`, `dark_cell`, `edge_cut` or `excluded` = True ({info['oversize']}, {info['dark_cell']}, {info['edge_cut']}, {info['excluded']} cells here).
- `evidence_tier` 1 = low confidence that the cell is more than noise; 3 = high.
- `region_rim` = True ({info['region_rim']} cells): the cell is whole, but touches a cell outside the segmented slab, so its
  neighbour count is incomplete and its layer can be too high.
- `source` = corrected: the cell was split, merged or redrawn by hand. Its geometry was measured again; the columns that
  only the automatic segmentation produces are empty for it. Neighbours of a corrected cell keep their automatic neighbour count.
- Apart from those corrections the cells are the automatic result; there is no measured accuracy for it yet.
""")
    # ---- all regions of this run together
    rd = os.path.dirname(os.path.abspath(out)); ix = []; tabs = []
    for f in sorted(glob.glob(os.path.join(rd, '*', 'region.json'))):
        j = json.load(open(f)); nm = j['region']; p = os.path.join(os.path.dirname(f), f'{nm}_cells.csv')
        if os.path.exists(p):
            ix.append({k: j[k] for k in ('region', 'box_zyx', 'cells', 'cells_automatic', 'cells_corrected', 'stack_origin_zyx_in_scan', 'stack_shape_zyx', 'made')})
            tabs.append(pd.read_csv(p, low_memory=False))
    pd.DataFrame(ix).to_csv(os.path.join(rd, 'index.csv'), index=False)
    pd.concat(tabs, ignore_index=True).to_csv(os.path.join(rd, 'cells_all_regions.csv'), index=False)
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + (f's10 region {name}: {what} -> {out}; {info["cells"]} cells ({info["cells_corrected"]} corrected by hand, '
                                                   f'packages with corrections {info["packages_with_corrections"]}); stack {list(local.shape)} at {info["stack_origin_zyx_in_scan"]}; '
                                                   f'whole in the stack {whole} of {len(rows)}; signal {signal}')
    print(line, flush=True)
    try:
        with open(os.path.join(work, 'log.txt'), 'a') as f:
            f.write(line + '\n')
    except OSError:                                # a work folder that cannot be written (read-only copy): the region is still made
        pass


if __name__ == '__main__':
    main()
