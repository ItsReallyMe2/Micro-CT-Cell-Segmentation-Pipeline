#!/usr/bin/env python
"""
s08_analyze.py - cell morphology of one organ package in the organ's own coordinate system.

Modelled on 3DCellAtlas (Montenegro-Johnson et al. 2015, Plant Cell 27:1018), which measures every cell along the
longitudinal, radial and circumferential direction of a cylindrical organ. Meristems and buds are domes, so the three
directions are defined from the organ surface and the organ axis:
    radial          straight out through the nearest surface (anticlinal); from the gradient of the depth map
    longitudinal    along the surface towards the tip of the organ (meridional)
    circumferential around the organ axis, perpendicular to the other two
The organ axis is the mean outward direction of the organ's free surface (override with --axis). The tip (apex) is the
point of the organ furthest along that axis. Cell layers counted from the surface (L1, L2, L3+) take the place of
the cell types of the paper.

Per cell: volume, surface area, length along each direction (through the cell centre, as in the paper, plus the full
extent along that direction), anisotropy = each length / sum of the three, layer, depth, distance from the tip.
Statistics: per layer, and per layer x position along the axis, with 95 % confidence intervals (sizes: geometric
mean, from the logarithms, as in the paper).

Usage:  python s08_analyze.py --pkg PACKAGE [--use auto|corrected] [--axis dz,dy,dx] [--bin VOXELS] [--min-n 5]
Writes: PACKAGE/analysis_<auto|corrected>/ cells_analysis.csv, stats_by_layer.csv, stats_by_layer_position.csv,
        frame.json, maps_section.png, profiles.png, clusters.png
"""
import argparse, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import ndimage as ndi, stats
import mregion

LOG_METRICS = ['volume', 'surface_area', 'len_long', 'len_rad', 'len_circ']
LIN_METRICS = ['aniso_long', 'aniso_rad', 'aniso_circ', 'sphericity', 'n_neighbours']
LAYER_COL = {'L1': '#0072B2', 'L2': '#E69F00', 'L3+': '#009E73'}


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9), n[..., 0]


def ray_length(mask, c, d, step=0.25):
    """Distance between the two points where a line through c along +-d leaves the cell (the paper's cell length)."""
    t = np.arange(0, float(np.linalg.norm(mask.shape)) + 1, step); total = 0.0
    for sgn in (1.0, -1.0):
        p = np.round(c + sgn * t[:, None] * d).astype(int)
        ok = np.all((p >= 0) & (p < mask.shape), axis=1)
        inside = np.zeros(len(t), bool); inside[ok] = mask[p[ok, 0], p[ok, 1], p[ok, 2]]
        if not inside[0]:
            return np.nan                                       # centre lies outside the cell (strongly curved cell)
        total += (len(t) if inside.all() else int(np.argmin(inside))) * step
    return total


def ci(v, log, min_n):
    v = np.asarray(v, float); v = v[np.isfinite(v) & ((v > 0) | (not log))]; n = len(v)
    if n == 0:
        return 0, np.nan, np.nan, np.nan
    x = np.log(v) if log else v; m = x.mean(); back = np.exp if log else (lambda q: q)
    if n < min_n:
        return n, float(back(m)), np.nan, np.nan
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return n, float(back(m)), float(back(m - h)), float(back(m + h))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--pkg', required=True); ap.add_argument('--use', choices=['auto', 'corrected'])
    ap.add_argument('--axis'); ap.add_argument('--bin', type=float); ap.add_argument('--min-n', type=int, default=5)
    a = ap.parse_args()
    pkg = mregion.Package(a.pkg, use=a.use); lab = pkg.labels; meta = pkg.meta; vs = float(meta['voxel_size_um'])
    out = os.path.join(a.pkg, f'analysis_{pkg.source}'); os.makedirs(out, exist_ok=True)
    region = pkg.region
    t, E, depth = mregion.measure(lab, pkg.z(), pkg.tissue, pkg.resp, pkg.bright, region, meta)
    t['excluded'] = t.local_label.isin(pkg.excluded)
    cellreg = np.zeros(int(lab.max()) + 1, bool); cellreg[t.local_label[t.in_region].values] = True
    organ = cellreg[lab]                                        # voxels of the organ's cells
    # ---- organ frame
    g = np.stack(np.gradient(ndi.gaussian_filter(depth, 3.0)), -1)
    free = organ & (depth > 0) & (depth <= 2.5)
    if not free.any():
        raise SystemExit('the selected organ has no free surface inside the package: its layers and directions cannot be defined')
    nrm, _ = unit(-g[free]); mean = nrm.mean(0); conf = float(np.linalg.norm(mean))
    axis = unit(np.array([float(v) for v in a.axis.split(',')]))[0] if a.axis else mean / max(conf, 1e-9)
    pts = np.argwhere(organ); c0 = pts.mean(0); hp = (pts - c0) @ axis; apex = c0 + axis * np.quantile(hp, 0.999)
    dmax = float(depth[organ].max())
    # ---- per-cell directions and lengths
    C = t[['cz', 'cy', 'cx']].values; ci_ = np.clip(np.round(C).astype(int), 0, np.array(lab.shape) - 1)
    e_rad, gm = unit(-g[ci_[:, 0], ci_[:, 1], ci_[:, 2]]); del g
    lon = axis - (e_rad @ axis)[:, None] * e_rad; e_long, ln = unit(lon); e_circ = np.cross(e_long, e_rad)
    rad_ok = gm >= 0.2; tan_ok = rad_ok & (ln >= 0.3)
    objs = ndi.find_objects(lab); L = np.full((len(t), 3), np.nan); X = np.full((len(t), 3), np.nan)
    for r, (k, c) in enumerate(zip(t.local_label.values, C)):
        sl = objs[k - 1]; mask = lab[sl] == k; off = np.array([s.start for s in sl]); p = np.argwhere(mask) - (c - off)
        for j, (d, ok) in enumerate(((e_long[r], tan_ok[r]), (e_rad[r], rad_ok[r]), (e_circ[r], tan_ok[r]))):
            if ok:
                L[r, j] = ray_length(mask, c - off, d); pr = p @ d; X[r, j] = pr.max() - pr.min() + 1.0
    for j, nm in enumerate(('long', 'rad', 'circ')):
        t[f'len_{nm}'] = L[:, j]; t[f'ext_{nm}'] = X[:, j]
        for q, vec in zip('zyx', (e_long, e_rad, e_circ)[j].T):
            t[f'dir_{nm}_{q}'] = vec
    tot = L.sum(1)
    for j, nm in enumerate(('long', 'rad', 'circ')):
        t[f'aniso_{nm}'] = L[:, j] / tot
    t['dist_from_tip'] = (apex - C) @ axis
    v = C - c0; t['dist_from_axis'] = np.linalg.norm(v - (v @ axis)[:, None] * axis, axis=1)
    t['rel_depth'] = t.depth / max(dmax, 1e-6)
    t['layer_class'] = np.select([t.layer == 1, t.layer == 2, t.layer >= 3], ['L1', 'L2', 'L3+'], '')
    t['volume'] = t.volume_vox.astype(float)
    t['valid'] = t.in_region & ~t.box_cut & ~t.oversize & ~t.dark_cell & ~t.excluded & (t.layer_class != '')
    val = t[t.valid]
    binw = a.bin or max(4.0, float(np.round(val[val.layer_class == 'L1'].len_long.median())) if val.len_long.notna().any() else 10.0)
    t['pos'] = np.floor(t.dist_from_tip / binw).astype(int); val = t[t.valid]
    scale = dict(volume=vs ** 3, surface_area=vs ** 2, len_long=vs, len_rad=vs, len_circ=vs); unit_name = 'um' if vs != 1.0 else 'voxel'
    def table(groups):
        rows = []
        for key, grp in val.groupby(groups):
            key = key if isinstance(key, tuple) else (key,)
            for mtr in LOG_METRICS + LIN_METRICS:
                n, m, lo, hi = ci(grp[mtr].values * scale.get(mtr, 1.0), mtr in LOG_METRICS, a.min_n)
                rows.append(dict(zip(groups, key), metric=mtr, n=n, mean=m, ci_low=lo, ci_high=hi, kind='geometric mean' if mtr in LOG_METRICS else 'mean'))
        return pd.DataFrame(rows)
    by_layer = table(['layer_class']); by_pos = table(['layer_class', 'pos'])
    by_pos['dist_from_tip_mid'] = (by_pos.pos + 0.5) * binw * vs
    t.to_csv(os.path.join(out, 'cells_analysis.csv'), index=False)
    by_layer.to_csv(os.path.join(out, 'stats_by_layer.csv'), index=False); by_pos.to_csv(os.path.join(out, 'stats_by_layer_position.csv'), index=False)
    frame = dict(package=meta['name'], labels=pkg.source, selection=meta['selection'], voxel_size_um=vs, unit=unit_name,
                 axis_zyx=axis.tolist(), axis_from='user' if a.axis else 'mean outward direction of the free surface', axis_confidence=conf,
                 centre_zyx=c0.tolist(), tip_zyx=apex.tolist(), max_depth=dmax, position_bin=binw,
                 cells_in_package=int(len(t)), cells_of_organ=int(t.in_region.sum()), cells_valid=int(t.valid.sum()),
                 left_out=dict(cut_by_package_border=int((t.in_region & t.box_cut).sum()), oversize=int((t.in_region & t.oversize).sum()),
                               dark=int((t.in_region & t.dark_cell).sum()), excluded_by_hand=int((t.in_region & t.excluded).sum()),
                               not_connected_to_surface=int((t.in_region & (t.layer_class == '') & ~t.oversize & ~t.dark_cell).sum())),
                 valid_without_radial_direction=int((t.valid & ~rad_ok).sum()), valid_without_tangential_directions=int((t.valid & ~tan_ok).sum()),
                 valid_centre_outside_cell=int((t.valid & tan_ok & t.len_long.isna()).sum()))
    json.dump(frame, open(os.path.join(out, 'frame.json'), 'w'), indent=1)
    print(json.dumps(frame, indent=1)); print(by_layer.pivot(index='metric', columns='layer_class', values='mean').round(3).to_string())
    figures(out, pkg, lab, t, by_pos, axis, c0, organ, vs, unit_name, a.min_n)


def figures(out, pkg, lab, t, by_pos, axis, c0, organ, vs, unit_name, min_n):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False})
    u3 = {'voxel': 'voxels', 'um': 'µm'}[unit_name]
    # ---- section through the organ axis (tip at the top)
    k = int(np.argmin(np.abs(axis))); b = np.zeros(3); b[k] = 1.0; b = unit(b - (b @ axis) * axis)[0]
    pts = np.argwhere(organ)[::7] - c0; pu = pts @ b; pv = pts @ axis
    uu = np.arange(np.floor(pu.min()) - 4, np.ceil(pu.max()) + 5); vv = np.arange(np.ceil(pv.max()) + 4, np.floor(pv.min()) - 5, -1.0)
    P = np.round(c0 + uu[None, :, None] * b + vv[:, None, None] * axis).astype(int)
    ok = np.all((P >= 0) & (P < np.array(lab.shape)), axis=-1); Pc = np.clip(P, 0, np.array(lab.shape) - 1)
    sec = np.where(ok, lab[Pc[..., 0], Pc[..., 1], Pc[..., 2]], 0); sig = np.where(ok, pkg.signal[Pc[..., 0], Pc[..., 1], Pc[..., 2]], 0) / 257.0
    n = int(lab.max()) + 1
    def lut(col):
        l = np.full(n, np.nan); s = t[t.valid]; l[s.local_label.values] = s[col].values; return l
    grey = np.zeros(n, bool); grey[t.local_label[~t.valid].values] = True
    cls = np.full(n, np.nan); s = t[t.valid]; cls[s.local_label.values] = s.layer_class.map({'L1': 0, 'L2': 1, 'L3+': 2}).values
    panels = [('Cell layer', cls, None, ''), ('Volume', lut('volume') * vs ** 3, 'viridis', f'{u3}³'),
              ('Length towards the tip', lut('len_long') * vs, 'viridis', u3),
              ('Length outward', lut('len_rad') * vs, 'viridis', u3), ('Length around the axis', lut('len_circ') * vs, 'viridis', u3)]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0)); axs = axs.ravel()
    lo, hi = np.percentile(sig[sec > 0], [1, 99.5]) if (sec > 0).any() else (0, 255)
    axs[0].imshow(sig, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest'); axs[0].set_title('Section through the axis', loc='left')
    for ax, (title, val, cmap, cb) in zip(axs[1:], panels):
        bg = np.ones(sec.shape + (3,)); bg[grey[sec] & (sec > 0)] = 0.82
        ax.imshow(bg, interpolation='nearest')
        img = np.ma.masked_invalid(val[sec])
        if cmap is None:
            ax.imshow(img, cmap=ListedColormap([LAYER_COL[q] for q in ('L1', 'L2', 'L3+')]), vmin=-0.5, vmax=2.5, interpolation='nearest')
            ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in LAYER_COL.values()] + [plt.Rectangle((0, 0), 1, 1, color='0.82')],
                      labels=list(LAYER_COL) + ['not measured'], loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.16), handlelength=1, columnspacing=0.8)
        else:
            vals = val[np.isfinite(val)]; vmin, vmax = (np.percentile(vals, [2, 98]) if len(vals) else (0, 1))
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest'); fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02).set_label(cb)
        ax.set_title(title, loc='left')
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[0].plot([6, 6 + 50], [sec.shape[0] - 6] * 2, color='w', lw=2); axs[0].text(6, sec.shape[0] - 10, f'{50 * vs:g} {u3}', color='w', ha='left', va='bottom', fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'maps_section.png'), dpi=300); plt.close(fig)
    # ---- profiles along the axis
    names = dict(volume=f'Volume ({u3}³)', len_long=f'Length towards tip ({u3})', len_rad=f'Length outward ({u3})', len_circ=f'Length around axis ({u3})')
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3))
    for ax, (mtr, nm) in zip(axs, names.items()):
        for lc, col in LAYER_COL.items():
            d = by_pos[(by_pos.metric == mtr) & (by_pos.layer_class == lc) & (by_pos.n >= min_n)].sort_values('pos')
            if len(d):
                ax.plot(d.dist_from_tip_mid, d['mean'], '-o', color=col, ms=2.5, lw=1, label=lc); ax.fill_between(d.dist_from_tip_mid, d.ci_low, d.ci_high, color=col, alpha=0.2, lw=0)
        ax.set_ylabel(nm); ax.set_xlabel(f'Distance from tip ({u3})'); ax.margins(0.04)
    axs[0].legend(frameon=False, title='cell layer', title_fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'profiles.png'), dpi=300); plt.close(fig)
    # ---- cell length against relative depth (the cluster plot of the paper)
    fig, ax = plt.subplots(figsize=(3.4, 2.8)); s = t[t.valid & t.len_circ.notna()]
    for lc, col in LAYER_COL.items():
        q = s[s.layer_class == lc]; ax.scatter(q.rel_depth, q.len_circ * vs, s=3, color=col, alpha=0.5, lw=0, label=f'{lc} (n = {len(q)})')
    ax.set_xlabel('Relative depth (0 = surface, 1 = deepest point)'); ax.set_ylabel(f'Length around the axis ({u3})'); ax.legend(frameon=False, markerscale=3); ax.margins(0.04)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'clusters.png'), dpi=300); plt.close(fig)


if __name__ == '__main__':
    main()
