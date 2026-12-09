#!/usr/bin/env python
"""
s09_all_organs.py - quantification of every named organ of a run in one go, from the cleaned labels where they exist.

For each organ named in the organ selection (s06), except `other`:
  1. the organ package is made if it does not exist yet (s07 export; an existing package is never overwritten),
  2. if the package holds corrected labels, they are scored against the automatic ones (s07 import),
  3. the organ is analysed (s08): corrected labels if present, otherwise the automatic ones.
Then everything is put together.

Usage:  python s09_all_organs.py --work WORKDIR [--kit KITDIR] [--packages DIR] [--use best|auto] [--min-cells 50] [--workers N]

Writes WORKDIR/analysis_all/:
  organs_overview.csv       one row per organ: cells, valid cells, which labels were used (corrected / auto), what the
                            clean-up changed, axis confidence, status
  cells_all_organs.csv      every cell of every analysed organ: organ_name, labels, position in the scan, all measures
  stats_by_organ_layer.csv  means with 95 % confidence intervals per organ and cell layer
  organs_compare.png        the organs side by side
Sizes do not depend on the organ's shape. The three directional lengths do: read them together with axis_confidence
(near 0 = closed, ball-like organ: "towards the tip" is weakly defined).
"""
import argparse, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import mseg


def safe(name):
    return name.replace('/', '_')               # the folder name s07 export gives an organ by default


def run(args):
    r = subprocess.run([sys.executable] + args, capture_output=True, text=True)
    tail = (r.stderr.strip() or r.stdout.strip()).splitlines()[-1:] or ['']
    return r.returncode, tail[0]


def one_organ(job):
    name, work, kit, pkgs, use = job
    pkg = os.path.join(pkgs, safe(name)); res = dict(organ_name=name, package=pkg, status='ok', made_package=False)
    if not os.path.exists(os.path.join(pkg, 'meta.json')):
        rc, msg = run([os.path.join(HERE, 's07_proofread.py'), 'export', '--work', work, '--kit', kit, '--organ-name', name, '--out', pkgs, '--name', safe(name)])
        if rc:
            res['status'] = 'package failed: ' + msg; return res
        res['made_package'] = True
    corrected = os.path.exists(os.path.join(pkg, 'labels_corrected.tif'))
    if corrected and use == 'best':
        rc, msg = run([os.path.join(HERE, 's07_proofread.py'), 'import', '--pkg', pkg])
        if rc:
            res['status'] = 'import of corrections failed: ' + msg; return res
    src = 'corrected' if corrected and use == 'best' else 'auto'
    rc, msg = run([os.path.join(HERE, 's08_analyze.py'), '--pkg', pkg, '--use', src])
    if rc:
        res['status'] = 'analysis failed: ' + msg; return res
    res['labels'] = src; res['out'] = os.path.join(pkg, 'analysis_' + src)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True); ap.add_argument('--kit'); ap.add_argument('--packages')
    ap.add_argument('--use', choices=['best', 'auto'], default='best'); ap.add_argument('--min-cells', type=int, default=50)
    ap.add_argument('--workers', type=int)
    a = ap.parse_args(); work = a.work; kit = a.kit or os.path.join(work, 'organs'); pkgs = a.packages or os.path.join(work, 'proofread')
    p = os.path.join(kit, 'organs_manual.csv')
    if not os.path.exists(p):
        raise SystemExit(f'no organ assignment in {kit}: mark the organs (organs_napari.py) and run  python s06_organs.py apply --work {work}')
    om = pd.read_csv(p, keep_default_na=False); counts = om[om.organ_name != ''].groupby('organ_name').size()
    todo = [n for n in counts.index if n != 'other' and not n.startswith('other/')]
    small = [n for n in todo if counts[n] < a.min_cells]; todo = [n for n in todo if n not in small]
    if not todo:
        raise SystemExit('no named organs to analyse (the organ named `other` is left out)')
    out = os.path.join(work, 'analysis_all'); os.makedirs(out, exist_ok=True); os.makedirs(pkgs, exist_ok=True)
    nw = a.workers or max(1, min(len(todo), (os.cpu_count() or 2) - 2))
    with ThreadPoolExecutor(nw) as ex:
        results = list(ex.map(one_organ, [(n, work, kit, pkgs, a.use) for n in todo]))
    rows = []; cells = []; stats = []
    for r in results:
        row = dict(organ_name=r['organ_name'], cells_assigned=int(counts[r['organ_name']]), status=r['status'], labels=r.get('labels', ''))
        if r['status'] == 'ok':
            f = json.load(open(os.path.join(r['out'], 'frame.json'))); meta = json.load(open(os.path.join(r['package'], 'meta.json')))
            row.update(cells_of_organ=f['cells_of_organ'], cells_valid=f['cells_valid'], axis_confidence=round(f['axis_confidence'], 3), unit=f['unit'],
                       excluded_by_hand=f['left_out']['excluded_by_hand'], cut_by_package_border=f['left_out']['cut_by_package_border'],
                       oversize=f['left_out']['oversize'], dark=f['left_out']['dark'], not_connected_to_surface=f['left_out']['not_connected_to_surface'],
                       valid_without_tangential_directions=f['valid_without_tangential_directions'])
            if r['labels'] == 'corrected':
                acc = json.load(open(os.path.join(r['package'], 'accuracy.json')))
                row.update({k: acc[k] for k in ('cells_automatic', 'cells_corrected', 'automatic_cells_unchanged', 'automatic_cells_over_split',
                                                'automatic_cells_under_split', 'automatic_cells_removed', 'automatic_cells_reshaped')})
                row.update(vi_split=round(acc['vi_split'], 5), vi_merge=round(acc['vi_merge'], 5), adapted_rand_error=round(acc['adapted_rand_error'], 5))
            c = pd.read_csv(os.path.join(r['out'], 'cells_analysis.csv'), low_memory=False); c = c[c.in_region].copy()
            o = meta['origin_zyx']
            c.insert(0, 'organ_name', r['organ_name']); c.insert(1, 'labels', r['labels'])
            for i, ax in enumerate('zyx'):
                c.insert(3 + i, f'scan_{ax}', (c[f'c{ax}'] + o[i]).round(1))
            cells.append(c)
            s = pd.read_csv(os.path.join(r['out'], 'stats_by_layer.csv')); s.insert(0, 'organ_name', r['organ_name']); s.insert(1, 'labels', r['labels']); stats.append(s)
        row['package'] = r['package']; rows.append(row)
    for n in small:
        rows.append(dict(organ_name=n, cells_assigned=int(counts[n]), status=f'skipped: fewer than {a.min_cells} cells', labels=''))
    ov = pd.DataFrame(rows); ov.to_csv(os.path.join(out, 'organs_overview.csv'), index=False)
    if cells:
        pd.concat(cells, ignore_index=True).to_csv(os.path.join(out, 'cells_all_organs.csv'), index=False)
        st = pd.concat(stats, ignore_index=True); st.to_csv(os.path.join(out, 'stats_by_organ_layer.csv'), index=False)
        figure(out, st, ov)
    show = [k for k in ('organ_name', 'status', 'labels', 'cells_of_organ', 'cells_valid', 'axis_confidence', 'automatic_cells_unchanged',
                        'automatic_cells_over_split', 'automatic_cells_under_split') if k in ov]
    mseg.log(work, f's09 all organs: {int((ov.status == "ok").sum())} of {len(ov)} named organs analysed '
                   f'({int((ov.labels == "corrected").sum())} from corrected labels, {int((ov.labels == "auto").sum())} from automatic labels); results in {out}\n'
                   + ov[show].to_string(index=False))


def figure(out, st, ov):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False})
    okv = ov[ov.status == 'ok']; organs = list(okv.organ_name); unit = {'voxel': 'voxels', 'um': 'µm'}[okv.unit.iloc[0]]
    panels = [('volume', f'Cell volume ({unit}³)'), ('len_long', f'Length towards the tip ({unit})'), ('len_rad', f'Length outward ({unit})'), ('len_circ', f'Length around the axis ({unit})')]
    col = {'L1': '#0072B2', 'L2': '#E69F00', 'L3+': '#009E73'}
    fig, axs = plt.subplots(1, 4, figsize=(max(7.2, 4 * (0.45 * len(organs) + 0.9)), 2.9), constrained_layout=True)
    for ax, (mtr, title) in zip(axs, panels):
        for j, lay in enumerate(('L1', 'L2', 'L3+')):
            s = st[(st.metric == mtr) & (st.layer_class == lay)].set_index('organ_name').reindex(organs)
            x = np.arange(len(organs)) + (j - 1) * 0.22
            ax.errorbar(x, s['mean'], yerr=[s['mean'] - s.ci_low, s.ci_high - s['mean']], fmt='o', ms=3.5, lw=1, capsize=2, color=col[lay], label=lay)
        ax.set_xticks(np.arange(len(organs)))
        ax.set_xticklabels([n + (' *' if l == 'corrected' else '') for n, l in zip(okv.organ_name, okv.labels)], rotation=30, ha='right')
        ax.set_xlim(-0.6, len(organs) - 0.4); ax.set_ylabel(title)
    axs[0].legend(title='cell layer', frameon=False, title_fontsize=7)
    if (okv.labels == 'corrected').any():
        fig.supxlabel('* cells cleaned by hand; other organs: automatic cells', fontsize=7, x=0.01, ha='left')
    fig.savefig(os.path.join(out, 'organs_compare.png'), dpi=200); plt.close(fig)


if __name__ == '__main__':
    main()
