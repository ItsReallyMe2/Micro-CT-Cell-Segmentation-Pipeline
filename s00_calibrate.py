#!/usr/bin/env python
"""
s00_calibrate.py - per-scan calibration. Everything downstream works in noise units
    z = (grey - bg_mean) / noise_sigma
so that parameters transfer between scans with different grey scaling.

Measures, in automatically located empty-background cubes inside the sample tube:
    bg_mean, noise_sigma, band-pass (DoG) noise, number of grey levels actually present,
    and the NULL distribution of the per-cell evidence (weakest-wall height, seed SNR) obtained by
    running the cell segmentation on pure background noise. Cell confidence is later expressed
    against this null.

Usage:  python s00_calibrate.py --input scan.tif --work WORKDIR [--config my_config.json] [--crop z0:z1,y0:y1,x0:x1]
                               [--peel-mode none|layers|depth|erode] [--peel N] [--peel-air]
                               [--peel-class all|objects_only|unresolved] [--peel-max-tier K]
                               [--tight-mask] [--tight-mask-level F] [--tight-mask-trim N] [--tight-mask-width W]
                               [--drop-dark-cells] [--dark-cell-share S]
Writes: WORKDIR/config_used.json, WORKDIR/manifest.json, WORKDIR/log.txt
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage as ndi
import mseg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True); ap.add_argument('--work', required=True)
    ap.add_argument('--config'); ap.add_argument('--crop')
    ap.add_argument('--crop-margin', help="voxels, or 'full': make the masks on the crop box enlarged by this much and keep the cells whose centre lies inside the box (for a box that cuts through tissue)")
    ap.add_argument('--peel-mode', choices=mseg.PEEL_MODES, help='peeling of the outer layers (default: none)')
    ap.add_argument('--peel', type=float, help='layers: number of cell layers; depth and erode: voxels')
    ap.add_argument('--peel-air', action='store_true', help='count enclosed air spaces as outside as well')
    ap.add_argument('--peel-class', choices=mseg.PEEL_CLASSES, help='peel only where the tissue beneath the surface has this wall class (default: all)')
    ap.add_argument('--peel-max-tier', type=int, choices=(0, 1, 2, 3), help='layers / depth: peel only cells with evidence tier <= K (default 0 = off)')
    ap.add_argument('--tight-mask', action='store_true', help='tighter tissue mask: opens narrow dark gaps between organs and trims the halo (s01)')
    ap.add_argument('--tight-mask-level', type=float, help='strength of --tight-mask: darkness level as a fraction of the local bright level (default 0.4; higher = more aggressive); implies --tight-mask')
    ap.add_argument('--tight-mask-trim', type=float, help='--tight-mask: depth in voxels to which dark voxels are removed at the surface through any opening (default 4); implies --tight-mask')
    ap.add_argument('--tight-mask-width', type=float, help='--tight-mask: minimum channel width in voxels for unlimited advance (default 4); implies --tight-mask')
    ap.add_argument('--dark-cell-share', type=float, help='verification: bright share below which a cell reaching the outside is flagged dark_cell (default 0.2)')
    ap.add_argument('--drop-dark-cells', action='store_true', help='leave cells flagged dark_cell (space between organs, not tissue) out of the exported stacks')
    ap.add_argument('--validate', nargs='?', const='clear', choices=('clear', 'unresolved', 'dense', 'all'),
                    help='second opinion by Cellpose on this tissue (default: clear = transition tissue and tissue with resolved walls); see s02b_validate.py')
    ap.add_argument('--validate-scale', type=int, choices=(1, 2, 3), help='enlargement of the image before Cellpose (default 2)')
    ap.add_argument('--validate-max-blocks', type=int, help='trial: validate only this many blocks')
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    cfg = dict(mseg.PIPELINE_DEFAULTS); cfg['seg'] = dict(mseg.DEFAULTS)
    if a.config:
        user = json.load(open(a.config))
        cfg['seg'].update(user.pop('seg', {})); cfg.update(user)
    if a.crop:
        if cfg.get('crop_region') and cfg.get('crop') != a.crop:
            print('--crop replaces the turned box of the configuration file', flush=True)
            cfg['crop_region'] = None
        cfg['crop'] = a.crop
    if a.crop_margin is not None:
        cfg['crop_margin'] = a.crop_margin
    if a.peel_mode:
        cfg['peel_mode'] = a.peel_mode
    if a.peel is not None:
        cfg['peel_n'] = a.peel
    if a.peel_air:
        cfg['peel_air'] = True
    for key, val in (('mask_refine_frac', a.tight_mask_level), ('mask_refine_trim', a.tight_mask_trim), ('mask_refine_width', a.tight_mask_width)):
        if val is not None:
            cfg[key] = val; cfg['mask_refine'] = True
    if a.dark_cell_share is not None:
        cfg['dark_cell_share'] = a.dark_cell_share
    if a.tight_mask:
        cfg['mask_refine'] = True
    if a.drop_dark_cells:
        cfg['drop_dark_cells'] = True
    for key, val in (('validate', a.validate), ('cp_scale', a.validate_scale), ('cp_max_blocks', a.validate_max_blocks)):
        if val is not None:
            cfg[key] = val
    if cfg['validate'] not in ('none', 'clear', 'unresolved', 'dense', 'all'):
        raise SystemExit(f"validate must be none, clear, unresolved, dense or all (got {cfg['validate']!r})")
    if a.peel_class:
        cfg['peel_class'] = a.peel_class
    if a.peel_max_tier is not None:
        cfg['peel_max_tier'] = a.peel_max_tier
    if cfg['peel_class'] not in mseg.PEEL_CLASSES:
        raise SystemExit(f'peel_class must be one of {mseg.PEEL_CLASSES}')
    if cfg['peel_mode'] == 'erode' and int(cfg['peel_max_tier']):
        raise SystemExit('--peel-max-tier cannot be used with peel mode erode: evidence tiers exist only after segmentation (use --peel-class)')
    if cfg['peel_mode'] not in mseg.PEEL_MODES:
        raise SystemExit(f'peel_mode must be one of {mseg.PEEL_MODES}')
    if cfg['peel_mode'] != 'none' and not float(cfg['peel_n']) > 0:
        raise SystemExit(f"peel mode '{cfg['peel_mode']}' needs --peel N with N > 0 (layers: cell layers; depth, erode: voxels)")
    if cfg['peel_mode'] == 'layers' and float(cfg['peel_n']) != int(cfg['peel_n']):
        raise SystemExit('peel mode layers needs a whole number of layers')
    json.dump(cfg, open(os.path.join(a.work, 'config_used.json'), 'w'), indent=1)

    raw = mseg.open_raw(a.input, a.work)          # calibration always uses the WHOLE stack, also when a crop is set
    mseg.log(a.work, f'input {a.input} shape {raw.shape} dtype {raw.dtype}')
    mg = cfg.get('crop_margin') or 0
    try:
        mg = 10 ** 9 if str(mg).strip().lower() == 'full' else int(float(mg))
    except ValueError:
        raise SystemExit(f"crop margin must be a number of voxels or 'full', not {mg!r}")
    if mg > 0 and cfg.get('crop') and not cfg.get('crop_inner'):      # crop_inner: the margin is already in `crop` (config_used.json re-used)
        inner = mseg.parse_crop(cfg['crop'], raw.shape)
        reg = dict(cfg['crop_region']) if cfg.get('crop_region') else dict(axis=0, polygon=[[inner[1].start - 0.5, inner[2].start - 0.5], [inner[1].start - 0.5, inner[2].stop - 0.5],
                                                                                           [inner[1].stop - 0.5, inner[2].stop - 0.5], [inner[1].stop - 0.5, inner[2].start - 0.5]])
        ax = int(reg['axis']); reg.setdefault('range', [inner[ax].start, inner[ax].stop])
        cfg['crop_inner'] = ','.join(f'{s.start}:{s.stop}' for s in inner); cfg['crop_region'] = reg
        cfg['crop'] = ','.join(f'{max(s.start - mg, 0)}:{min(s.stop + mg, n)}' for s, n in zip(inner, raw.shape))
        json.dump(cfg, open(os.path.join(a.work, 'config_used.json'), 'w'), indent=1)
        mseg.log(a.work, f"crop margin {'full' if mg >= 10 ** 9 else mg}: masks and segmentation work on the box {cfg['crop']}; cells are kept, whole, when their centre point "
                         f"lies inside the crop {cfg['crop_inner']}. Positions in the outputs count from the corner of the larger box")
    elif mg > 0 and not cfg.get('crop'):
        mseg.log(a.work, 'crop margin: no crop is set, nothing to enlarge')
    if cfg.get('crop_region'):
        try:
            ax, inside, _ = mseg.crop_region(cfg, raw.shape)
        except Exception as e:
            raise SystemExit(f'crop_region is not readable ({e}): it is written by crop_napari.py as {{"axis": a, "polygon": [[r, c], ...]}}')
        if not cfg.get('crop') or not inside.any():
            raise SystemExit('crop_region lies outside the crop box: save the crop again with crop_napari.py')
        if not cfg.get('crop_inner') or 'angle' in cfg['crop_region']:
            mseg.log(a.work, f"turned crop box: outline in the {'-'.join(c for c in 'zyx' if c != 'zyx'[ax])} plane, {100 * inside.mean():.0f} % of the straight box {cfg['crop']} around it; "
                             f'masks are made for the straight box, cells are kept when their centre point lies inside the turned box')
    mseg.log(a.work, f"tight mask: {bool(cfg['mask_refine'])} (level {cfg['mask_refine_frac']}, trim {cfg['mask_refine_trim']}, width {cfg['mask_refine_width']}); dark-cell share {cfg['dark_cell_share']}; drop dark cells at export: {bool(cfg['drop_dark_cells'])}")
    mseg.log(a.work, f"peel: mode {cfg['peel_mode']}, n {cfg['peel_n']}, air spaces count as outside: {bool(cfg['peel_air'])}, "
                     f"restricted to class: {cfg['peel_class']}, to evidence tier <=: {int(cfg['peel_max_tier']) or 'off'}")
    st = 8
    sub = np.ascontiguousarray(raw[::st, ::st, ::st]).astype(np.float32)
    hist = np.bincount(sub.astype(np.int64).ravel(), minlength=int(sub.max()) + 1).astype(float); hist[0] = 0
    mode = int(np.argmax(ndi.gaussian_filter1d(hist, 2.0)))                       # background is the dominant level
    lowhalf = sub[(sub > 0) & (sub <= mode)]
    sig0 = float(np.sqrt(np.mean((lowhalf - mode) ** 2))) or 1.0                  # rough sigma from the lower half-peak
    sm = ndi.gaussian_filter(sub, 1.5)
    ok = np.abs(sm - mode) < 0.7 * sig0
    ok[[0, -1]] = False; ok[:, [0, -1]] = False; ok[:, :, [0, -1]] = False
    dt = ndi.distance_transform_edt(ok) * st
    side = int(cfg['calib_cube']); cubes = []; centres = []
    order = np.argsort(-dt.ravel())
    for flat in order[:200000:50]:
        r = dt.ravel()[flat]
        if r < 40:
            break
        s = int(min(side, 2 * r / np.sqrt(3))) // 2 * 2
        if s < 48:
            break
        c = np.array(np.unravel_index(flat, dt.shape)) * st
        if centres and np.abs(np.array(centres) - c).max(1).min() < s:
            continue
        sl = tuple(slice(int(ci - s // 2), int(ci + s // 2)) for ci in c)
        if any(x.start < 0 or x.stop > n for x, n in zip(sl, raw.shape)):
            continue
        cubes.append(np.ascontiguousarray(raw[sl]).astype(np.float32)); centres.append(c)
        if len(cubes) == int(cfg['calib_n_cubes']):
            break
    if not cubes:
        raise SystemExit('no empty background region found: calibrate on the full scan, not on a tissue-only crop')
    means = [float(c.mean()) for c in cubes]; sds = [float(c.std()) for c in cubes]
    bg_mean = float(np.mean(means)); sigma = float(np.sqrt(np.mean(np.square(sds))))
    seg = cfg['seg']; dogs = []; null_p = []; null_s = []
    for c in cubes:
        z = (c - bg_mean) / sigma
        d = ndi.gaussian_filter(z, seg['dog_large']) - ndi.gaussian_filter(z, seg['dog_small'])
        mg = int(3 * seg['dog_large']) + 1
        dogs.append(d[mg:-mg, mg:-mg, mg:-mg].std())
    dog_noise = float(np.mean(dogs))
    for c in cubes:                                # null: the segmentation run on noise only (no merging, no peel)
        z = (c - bg_mean) / sigma
        nullcfg = dict(seg); nullcfg.update(tau=1e9, peel=0, min_cell=0, lumen_t=-1e9)   # no lumen in the null: nothing is merged
        lab, info = mseg.segment_block(z, np.ones(z.shape, bool), dog_noise, nullcfg)
        inner = np.zeros(z.shape, bool); inner[12:-12, 12:-12, 12:-12] = True
        keep = np.zeros(len(info['persistence']), bool); keep[np.unique(lab[inner])] = True
        keep[np.unique(lab[~inner])] = False; keep[0] = False
        p = info['persistence'][keep]; null_p.append(p[np.isfinite(p)]); null_s.append(info['seed_snr'][keep])
    null_p = np.concatenate(null_p); null_s = np.concatenate(null_s)
    q = np.linspace(0, 1, 201)
    full = np.ascontiguousarray(raw[raw.shape[0] // 2])
    m = dict(input=os.path.abspath(a.input), shape=list(map(int, raw.shape)), dtype=str(raw.dtype),
             bg_mode=mode, bg_mean=bg_mean, noise_sigma=sigma, dog_noise=dog_noise,
             bg_cube_centres=[list(map(int, c)) for c in centres], bg_cube_side=[int(c.shape[0]) for c in cubes],
             bg_cube_means=means, bg_cube_sigmas=sds,
             grey_levels_in_mid_slice=int(len(np.unique(full))),
             null_n_cells=int(len(null_p)), null_quantiles=q.tolist(),
             null_persistence_q=np.quantile(null_p, q).tolist(), null_seed_snr_q=np.quantile(null_s, q).tolist())
    mseg.save_manifest(a.work, m)
    mseg.log(a.work, f'calibration: bg_mean {bg_mean:.3f}, noise_sigma {sigma:.3f}, dog_noise {dog_noise:.4f}, '
                     f'{len(cubes)} cubes of side {m["bg_cube_side"]}, grey levels {m["grey_levels_in_mid_slice"]}, '
                     f'null cells {len(null_p)}: persistence median {np.median(null_p):.3f} / 95% {np.quantile(null_p, .95):.3f} / 99% {np.quantile(null_p, .99):.3f}')


if __name__ == '__main__':
    main()
