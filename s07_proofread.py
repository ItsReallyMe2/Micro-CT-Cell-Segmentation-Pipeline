#!/usr/bin/env python
"""
s07_proofread.py - manual clean-up of one organ or box.

  export  cuts the selection out of a finished run into a self-contained package folder (see mregion.py) that opens in
          napari (python proofread_napari.py PACKAGE) or in MorphoGraphX (signal.tif -> Main, labels_auto.tif -> Work;
          save the corrected Work stack as PACKAGE/labels_corrected.tif).
  import  reads the corrected labels, measures the corrected cells and scores the automatic result against them.

  export-all  one package per organ, as run_all.sh does at its end: your named organs if the run has them (all names
          except `other`), otherwise the automatic pieces with at least --min-cells cells. A package that already
          holds corrections is left untouched.

Usage:  python s07_proofread.py export --work WORKDIR (--organ-name NAME [--kit KITDIR] | --organ N | --box z0:z1,y0:y1,x0:x1)
                                       [--name PACKAGENAME] [--out DIR] [--pad 6]
        python s07_proofread.py export-all --work WORKDIR [--kit KITDIR] [--out DIR] [--pad 6] [--min-cells 200]
        python s07_proofread.py import --pkg PACKAGE [--labels corrected_stack.tif]
Writes (export): PACKAGE/meta.json, signal.tif, labels_auto.tif, maps.npz, cells_auto.csv, review_list.csv
       (import): PACKAGE/cells_corrected.csv, accuracy.json, accuracy_by_class.csv
"""
import argparse, os, sys, json, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import mseg, mregion

KEEP = ['lumen_sigma', 'min_contact']                        # from cfg['seg']
KEEP_TOP = ['dark_cell_level', 'dark_cell_share', 'class_thresholds', 'max_cell_volume']


def export(a):
    work = a.work; raw, m, cfg = mseg.raw_view(work); shape = raw.shape
    t = mseg.read_cells(work); sel = None
    if a.organ_name:
        kit = a.kit or os.path.join(work, 'organs'); p = os.path.join(kit, 'organs_manual.csv')
        if not os.path.exists(p):
            raise SystemExit(f'{p} not found: run s06_organs.py prepare / organs_napari.py / s06_organs.py apply first')
        om = pd.read_csv(p).fillna({'organ_name': ''})
        hit = om[(om.organ_name == a.organ_name) | om.organ_name.str.startswith(a.organ_name + '/')]
        if hit.empty:
            raise SystemExit(f"no cells named '{a.organ_name}'; names available: {sorted(set(om.organ_name) - {''})}")
        sel = t[t.label.isin(hit.label)]; what = f'organ {a.organ_name}'; name = a.name or a.organ_name.replace('/', '_')
    elif a.organ is not None:
        sel = t[t['organ_auto' if 'organ_auto' in t else 'organ'] == a.organ]; what = f'automatic organ {a.organ}'; name = a.name or f'organ{a.organ:03d}'
        if sel.empty:
            raise SystemExit(f'no cells in automatic organ {a.organ}')
    if sel is not None:
        box = tuple(slice(max(int(sel[f'bbox_{ax}0'].min()) - a.pad, 0), min(int(sel[f'bbox_{ax}1'].max()) + a.pad, shape[i])) for i, ax in enumerate('zyx'))
    else:
        box = mseg.parse_crop(a.box, shape); what = f'box {a.box}'; name = a.name or 'box_' + a.box.replace(':', '-').replace(',', '_')
    out = os.path.join(a.out or os.path.join(work, 'proofread'), name)
    held = [f for f in ('labels_corrected.tif', 'edits.json') if os.path.exists(os.path.join(out, f))]
    if held and not a.overwrite:
        raise SystemExit(f'{out} already holds corrections ({", ".join(held)}). Nothing was changed.\n'
                         f'To go on with them:  python proofread_napari.py {out}\n'
                         f'To discard them and start again from the automatic cells: add --overwrite, or give another --name')
    os.makedirs(out, exist_ok=True)
    glob = np.asarray(np.load(os.path.join(work, 'labels.npy'), mmap_mode='r')[box])
    uniq, lab = np.unique(glob, return_inverse=True); lab = lab.reshape(glob.shape).astype(np.int32)
    if uniq[0] != 0:
        uniq = np.r_[0, uniq]; lab += 1
    n = len(uniq) - 1
    if n > mregion.MAX_LABELS:
        raise SystemExit(f'{n} cells in this box: more than a 16-bit label stack can hold ({mregion.MAX_LABELS}). Select a smaller organ or box.')
    tissue = mseg.sample_coarse(np.load(os.path.join(work, 'tissue2.npy'), mmap_mode='r'), box, 2) > 0
    resp = mseg.sample_coarse(np.load(os.path.join(work, 'resp4.npy'), mmap_mode='r'), box, 4).astype(np.float32)
    bright = mseg.sample_coarse(np.load(os.path.join(work, 'bright4.npy'), mmap_mode='r'), box, 4).astype(np.float32)
    if sel is not None:
        lut = np.zeros(int(uniq.max()) + 1, bool); lut[sel.label.values] = True; region = lut[glob]
    else:
        region = tissue.copy()
    del glob
    vs = float(cfg['voxel_size_um'])
    meta = dict(name=name, selection=what, source_work=os.path.abspath(work), input=m['input'], origin_zyx=[int(s.start) for s in box], shape=list(lab.shape),
                voxel_size_um=vs, bg_mean=m['bg_mean'], noise_sigma=m['noise_sigma'], n_cells_auto=int(n),
                settings={**{k: cfg['seg'][k] for k in KEEP}, **{k: cfg[k] for k in KEEP_TOP}})
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'), indent=1)
    sig = mregion.signal16(raw[box])
    mregion.write_tif16(os.path.join(out, 'signal.tif'), sig, vs); mregion.write_tif16(os.path.join(out, 'labels_auto.tif'), lab, vs)
    np.savez_compressed(os.path.join(out, 'maps.npz'), tissue=tissue, region=region, resp=resp.astype(np.float16), bright=bright.astype(np.float16))
    c, E, _ = mregion.measure(lab, mseg.to_z(np.asarray(raw[box]), m), tissue, resp, bright, region, meta)
    c.insert(1, 'label', uniq[c.local_label.values])
    c = c.merge(t[['label', 'evidence_tier', 'persistence', 'n_pieces', 'organ'] + [k_ for k_ in ('val_agreement', 'val_iou') if k_ in t]], on='label', how='left')
    c.to_csv(os.path.join(out, 'cells_auto.csv'), index=False)
    r = mregion.review_list(c); r.to_csv(os.path.join(out, 'review_list.csv'), index=False)
    if os.path.exists(os.path.join(out, 'labels_validation.tif')):
        os.remove(os.path.join(out, 'labels_validation.tif'))
    if mregion.ensure_validation(out, work)[0]:          # second segmentation of s02b_validate.py, if there is one
        r = pd.read_csv(os.path.join(out, 'review_list.csv'))
    for f in ('labels_corrected.tif', 'edits.json', 'excluded.csv', 'cells_corrected.csv', 'accuracy.json', 'accuracy_by_class.csv'):
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))          # a new export starts a new clean-up
    mseg.log(work, f's07 export: {what} -> {out}; box {[ (s.start, s.stop) for s in box ]}, {n} cells in the box, {int(c.in_region.sum())} in the selection, '
                   f'{len(r)} on the review list ({r.reason.str.split(":").str[0].value_counts().to_dict()})')


def export_all(a):
    work = a.work; kit = a.kit or os.path.join(work, 'organs'); p = os.path.join(kit, 'organs_manual.csv')
    t = mseg.read_cells(work); jobs = []
    if os.path.exists(p) and 'organ_name' in t:
        om = pd.read_csv(p).fillna({'organ_name': ''})
        names = sorted(n for n in set(om.organ_name) if n and n != 'other' and not n.startswith('other/'))
        jobs = [dict(organ_name=n, organ=None) for n in names]; kind = 'named organs'
    else:
        col = 'organ_auto' if 'organ_auto' in t else 'organ'
        n = t[(t[col] > 0) & ~t.oversize].groupby(col).size()
        jobs = [dict(organ_name=None, organ=int(k)) for k in n.index[n >= a.min_cells]]; kind = f'automatic pieces with at least {a.min_cells} cells'
    if not jobs:
        print(f'export-all: no organs to prepare ({kind})'); return
    done, kept, failed = [], [], []
    for j in jobs:
        b = argparse.Namespace(work=work, kit=a.kit, name=None, out=a.out, pad=a.pad, overwrite=False, box=None, **j)
        label = j['organ_name'] or f"organ{j['organ']:03d}"
        try:
            export(b); done.append(label)
        except SystemExit as e:                      # one organ that cannot be exported does not stop the others
            (kept if 'already holds corrections' in str(e) else failed).append((label, str(e).splitlines()[0]))
    root = a.out or os.path.join(work, 'proofread')
    print(f'export-all ({kind}): {len(done)} packages written in {root}: {", ".join(done) if done else "-"}')
    for label, why in kept:
        print(f'  kept as it is: {label} (holds your corrections; they belong to the segmentation they were made on)')
    for label, why in failed:
        print(f'  not prepared: {label}: {why}')
    mseg.log(work, f's07 export-all ({kind}): written {done}; kept with corrections {[k for k, _ in kept]}; not prepared {failed}')


def imp(a):
    pkg_dir = a.pkg; dst = os.path.join(pkg_dir, 'labels_corrected.tif')
    if a.labels:
        lab = mregion.read_labels(a.labels)
        vs = float(json.load(open(os.path.join(pkg_dir, 'meta.json')))['voxel_size_um'])
        mregion.write_tif16(dst, lab, vs)
    if not os.path.exists(dst):
        raise SystemExit(f'{dst} not found: save the corrected labels there (napari tool: Ctrl+S; MorphoGraphX: save the Work stack), or pass --labels FILE')
    pkg = mregion.Package(pkg_dir, use='corrected'); auto = mregion.read_labels(os.path.join(pkg_dir, 'labels_auto.tif')); corr = pkg.labels
    c, E, _ = mregion.measure(corr, pkg.z(), pkg.tissue, pkg.resp, pkg.bright, pkg.region, pkg.meta)
    ca = pd.read_csv(os.path.join(pkg_dir, 'cells_auto.csv'))
    # corrected cells that are identical to an automatic cell keep that cell's scan-wide label and evidence
    nc = int(corr.max()) + 1; both = (auto > 0) & (corr > 0)
    key, cnt = np.unique(auto[both].astype(np.int64) * nc + corr[both], return_counts=True); ka = key // nc; kc = key % nc
    va = np.bincount(auto.ravel()); vc = np.bincount(corr.ravel(), minlength=nc)
    same = (cnt == va[ka]) & (cnt == vc[kc])
    twin = dict(zip(kc[same].tolist(), ka[same].tolist()))
    c['auto_local_label'] = c.local_label.map(twin); c['edited'] = c.auto_local_label.isna()
    c = c.merge(ca[['local_label', 'label', 'evidence_tier', 'persistence', 'n_pieces']].rename(columns={'local_label': 'auto_local_label'}), on='auto_local_label', how='left')
    c['excluded'] = c.local_label.isin(pkg.excluded)
    c.to_csv(os.path.join(pkg_dir, 'cells_corrected.csv'), index=False)
    reg_auto = set(ca.local_label[ca.in_region])
    mask = pkg.region | np.isin(corr, c.local_label[c.in_region].values)
    summ, status = mregion.compare(auto, corr, mask)
    json.dump(summ, open(os.path.join(pkg_dir, 'accuracy.json'), 'w'), indent=1)
    ca['status'] = status[ca.local_label.values] if len(status) > ca.local_label.max() else 'reshaped'
    by = ca[ca.local_label.isin(reg_auto)].groupby('wall_class').status.value_counts().unstack(fill_value=0)
    by.to_csv(os.path.join(pkg_dir, 'accuracy_by_class.csv'))
    print(f"corrected labels read: {summ['cells_corrected']} cells (automatic: {summ['cells_automatic']}); edited cells {int(c.edited.sum())}; excluded {int(c.excluded.sum())}")
    print(json.dumps(summ, indent=1)); print(by.to_string())


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export'); e.add_argument('--work', required=True)
    g = e.add_mutually_exclusive_group(required=True); g.add_argument('--organ-name'); g.add_argument('--organ', type=int); g.add_argument('--box')
    e.add_argument('--kit'); e.add_argument('--name'); e.add_argument('--out'); e.add_argument('--pad', type=int, default=6)
    e.add_argument('--overwrite', action='store_true', help='replace a package that already holds corrections (they are deleted)')
    x = sub.add_parser('export-all'); x.add_argument('--work', required=True); x.add_argument('--kit'); x.add_argument('--out')
    x.add_argument('--pad', type=int, default=6); x.add_argument('--min-cells', type=int, default=200)
    i = sub.add_parser('import'); i.add_argument('--pkg', required=True); i.add_argument('--labels')
    a = ap.parse_args()
    dict(export=export, imp=imp, **{'export-all': export_all, 'import': imp})[a.cmd](a)


if __name__ == '__main__':
    main()
