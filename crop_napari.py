#!/usr/bin/env python
"""
crop_napari.py - choose the part of a scan to process by dragging a box (environment.yml).

    python crop_napari.py SCAN.tif [--factor K] [--out CROP.json]

The scan is shown as a light overview (every K-th voxel; K is chosen so that the longest side has about 500 voxels).
All numbers in the window and in the output are voxels of the full scan.

How to work
  1. Drag a rectangle over what you want to keep. It replaces the old box in the two directions you are looking at.
  2. Third direction: press the "roll dimensions" button of napari (lower left, or Ctrl+E) to look at the scan from the
     side, and drag a rectangle there. Or stay in the top view, move the slider and press "First slice = here" /
     "Last slice = here".
  3. Fine adjustment: type numbers in the panel on the right, or pick napari's "select shapes" tool and drag a corner.
  Turning the box: type an angle in "turn (degrees)", or pick napari's "select shapes" tool and drag the round handle
     beside the box. The box turns in the view you are looking at and stays straight in the third direction. Best
     order: draw the box with the right length and width, turn it, then drag it into place. Angle 0 makes it straight
     again. A turned box is not resampled: the pipeline reads the original voxels of the straight box around it and
     keeps the cells whose centre lies inside the turned box.
  The box is drawn yellow where the current slice lies inside it and grey where it lies outside.
  "Fit to tissue" puts the box around everything brighter than the background, plus a margin - a starting point.
  "Reset (whole scan)" starts again: the box becomes the whole scan, and the window goes back to the top view.
  4. Ctrl+S (or Save) writes CROP.json (default: SCAN_crop.json beside the scan) and prints the command to run.
     Nothing is copied: the pipeline reads the box from the full scan, and calibrates on the full scan.
  "Save cropped TIFF" also writes the box as a file of its own (for other programs; not needed by the pipeline).
     For a turned box this is the straight box around it, with unchanged voxels, and a crop file that fits it.
"""
import os, sys, json, argparse
import numpy as np

AX = 'zyx'


def open_scan(path):
    """3D stack without loading it: memory map for uncompressed TIFF, page by page for compressed ones."""
    import tifffile
    try:
        return tifffile.memmap(path, mode='r')
    except Exception:
        pass
    tf = tifffile.TiffFile(path); s = tf.series[0]
    if len(s.shape) != 3:
        raise SystemExit(f'{path}: expected a 3D grey stack, got shape {s.shape}')
    if len(s.pages) != s.shape[0]:
        print('compressed stack without one page per slice: reading it whole, this needs its full size in memory', flush=True)
        return s.asarray()

    class Pages:                                 # just enough of an array: shape, dtype, plane access
        shape = tuple(s.shape); dtype = s.dtype; ndim = 3
        def __getitem__(self, i):
            return s.pages[int(i)].asarray()
    return Pages()


def overview(raw, k):
    """Every k-th slice, each averaged over k x k pixels (reads 1/k of the file)."""
    Z, Y, X = raw.shape; y = Y // k * k; x = X // k * k
    out = np.empty((len(range(0, Z, k)), y // k, x // k), np.float32)
    for i, z in enumerate(range(0, Z, k)):
        p = np.asarray(raw[min(z + k // 2, Z - 1)])[:y, :x].astype(np.float32)
        out[i] = p.reshape(y // k, k, x // k, k).mean(axis=(1, 3))
    return out


def tissue_box(ov, k, shape, margin=24):
    """Box around everything clearly brighter than the background of the overview, plus `margin` voxels."""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    s = ndi.gaussian_filter(ov, 1.0); m = s > threshold_otsu(s)
    lab, n = ndi.label(m)
    if n == 0:
        return None
    size = np.bincount(lab.ravel()); size[0] = 0
    m = (size >= 0.01 * size.max())[lab]          # specks of noise or of a dense particle do not widen the box
    box = []
    for ax in range(3):
        i = np.flatnonzero(m.any(axis=tuple(a for a in range(3) if a != ax)))
        box.append([max(int(i[0]) * k - margin, 0), min((int(i[-1]) + 1) * k + margin, shape[ax])])
    return box


def crop_string(box):
    return ','.join(f'{a}:{b}' for a, b in box)


def rect_corners(centre, size, angle):
    """Corners (4, 2) of a rectangle in a plane (row, column): `size` = (side along the rows, side along the columns)
    before it is turned by `angle` degrees about its centre."""
    t = np.deg2rad(angle); u = np.array([np.cos(t), np.sin(t)]); w = np.array([-np.sin(t), np.cos(t)])
    a, b = size[0] / 2.0, size[1] / 2.0; c = np.asarray(centre, float)
    return np.array([c - a * u - b * w, c - a * u + b * w, c + a * u + b * w, c + a * u - b * w])


def rect_from_corners(v):
    """(centre, size, angle) of the rectangle closest to four corners given in order (a sheared one keeps its long
    side and its area). angle in degrees, -90 < angle <= 90."""
    v = np.asarray(v, float); e_w = v[1] - v[0]; e_u = v[3] - v[0]
    lu, lw = np.hypot(*e_u), np.hypot(*e_w); area = abs(e_u[0] * e_w[1] - e_u[1] * e_w[0])
    if lu >= lw:
        ang = np.degrees(np.arctan2(e_u[1], e_u[0])); lw = area / max(lu, 1e-9)
    else:
        ang = np.degrees(np.arctan2(e_w[1], e_w[0])) - 90.0; lu = area / max(lw, 1e-9)
    ang = (ang + 90.0) % 180.0 - 90.0
    if ang <= -90.0 + 1e-9:
        ang = 90.0
    return v.mean(0), (float(lu), float(lw)), float(ang)


def parse_crop(crop, shape):
    box = []
    for r, s in zip(crop.split(','), shape):
        a, b = r.split(':'); box.append([max(int(a) if a else 0, 0), min(int(b) if b else s, s)])
    return box


class CropTool:
    """State: box = [[z0, z1], [y0, y1], [x0, x1]] in voxels of the full scan (end exclusive).
    One rectangle in the shapes layer shows the box in the plane on screen; drawing or editing it changes the box.
    turn = None, or dict(axis, centre, size, angle): the box is turned in the plane of the two axes other than `axis`
    (centre and size in that plane, voxels of the full scan, a voxel's centre at its whole number); `box` then holds
    the straight box around it in that plane and the range along `axis`."""
    MIN = 8
    STRAIGHT = 0.5                               # degrees: a rectangle turned by less than this counts as straight

    def __init__(self, path, viewer, factor=None, out=None):
        self.path = os.path.abspath(path); self.v = viewer
        self.raw = open_scan(path); self.shape = tuple(int(n) for n in self.raw.shape)
        self.k = int(factor) if factor else max(1, int(np.ceil(max(self.shape) / 540)))
        self.out = out or os.path.splitext(self.path)[0] + '_crop.json'
        self.t = (self.k - 1) / 2                # centre of an overview voxel, in voxels of the full scan
        self.status(f'{os.path.basename(path)}: {self.shape[0]} x {self.shape[1]} x {self.shape[2]} voxels (z, y, x); building the 1/{self.k} overview ...')
        self.ov = overview(self.raw, self.k)
        lo, hi = np.percentile(self.ov, [1, 99.8])
        # scale and shift: the window's coordinates are voxels of the full scan
        self.image = viewer.add_image(self.ov, name=f'overview (1/{self.k})', colormap='gray', contrast_limits=(float(lo), float(hi)),
                                      scale=(self.k,) * 3, translate=(self.t,) * 3)
        self.box = [[0, n] for n in self.shape]; self.turn = None
        if os.path.exists(self.out):
            try:
                d = json.load(open(self.out)); self.box = parse_crop(d['crop'], self.shape)
                if d.get('crop_region'):
                    c, size, ang = rect_from_corners(d['crop_region']['polygon'])
                    self.turn = dict(axis=int(d['crop_region']['axis']), centre=c, size=size, angle=ang)
                self.status(f'box read from {self.out}')
            except Exception as e:
                self.box = [[0, n] for n in self.shape]; self.turn = None
                self.status(f'could not read {self.out} ({e}); starting with the whole scan')
        # same shift as the image: napari shows a shape only in the slice whose (whole-numbered) position it carries
        self.shapes = viewer.add_shapes(ndim=3, name='box', edge_width=max(self.k, 2), edge_color='yellow', face_color='transparent',
                                        translate=(self.t,) * 3)
        self._busy = False; self._dragging = False; self.listeners = []
        self.shapes.events.data.connect(self._on_shapes)
        self.shapes.events.mode.connect(self._keep_last)
        viewer.dims.events.point.connect(self._redraw); viewer.dims.events.order.connect(self._redraw)
        viewer.dims.events.ndisplay.connect(self._redraw)
        self._redraw(); self.shapes.mode = 'add_rectangle'; self._keep_last(); viewer.layers.selection.active = self.shapes

    # ---- box <-> rectangle ------------------------------------------------------------------------------------------
    def _plane(self):
        """(hidden axis, (row axis, column axis)) of the 2D view, or None in the 3D view."""
        d = tuple(self.v.dims.displayed)
        if len(d) != 2:
            return None
        return [a for a in range(3) if a not in d][0], d

    def _redraw(self, event=None):
        if self._busy:
            return
        self._busy = True
        try:
            pl = self._plane()
            if pl is None:
                self.shapes.data = []; return
            h, (r, c) = pl; pos = float(self.v.dims.point[h])
            (r0, r1), (c0, c1) = self.box[r], self.box[c]
            v = np.zeros((4, 3)); v[:, h] = pos
            if self.turn is not None and self.turn['axis'] == h:      # the view the box was turned in: its real outline
                q = rect_corners(self.turn['centre'], self.turn['size'], self.turn['angle'])
                v[:, min(r, c)] = q[:, 0]; v[:, max(r, c)] = q[:, 1]      # stored in (lower axis, higher axis) order
            else:                                    # other views: the straight box (around the turned one)
                v[:, r] = [r0 - 0.5, r0 - 0.5, r1 - 0.5, r1 - 0.5]; v[:, c] = [c0 - 0.5, c1 - 0.5, c1 - 0.5, c0 - 0.5]
            v -= self.t; v[:, h] = np.round(v[:, h])     # layer coordinates
            inside = self.box[h][0] - 0.5 <= pos <= self.box[h][1] - 0.5
            was_selected = len(self.shapes.selected_data) > 0 and str(self.shapes.mode) in ('select', 'direct')
            self.shapes.selected_data = set()
            self.shapes.data = []
            self.shapes.add_rectangles(v, edge_color='yellow' if inside else 'gray', face_color='transparent', edge_width=max(self.k, 2))
            if was_selected:                         # keep the handles, so the next corner can be dragged straight away
                self.shapes.selected_data = {0}
        finally:
            self._busy = False

    def _on_drag(self, layer, event):
        """napari changes the shape while the mouse moves; the box is read once, when the button is released."""
        self._dragging = True
        try:
            yield
            while event.type == 'mouse_move':
                yield
        finally:
            self._dragging = False
        # normally napari has finished the shape by now (see _keep_last); if not, read it without touching its shapes
        self._on_shapes(final=True, redraw=not getattr(layer, '_is_creating', False))

    def _keep_last(self, event=None):
        """napari appends its own mouse handler whenever the tool changes; ours has to run after it."""
        cb = self.shapes.mouse_drag_callbacks
        if self._on_drag in cb:
            cb.remove(self._on_drag)
        cb.append(self._on_drag)

    def _on_shapes(self, event=None, final=False, redraw=True):
        """The user drew or edited a rectangle: take its extent in the two directions on screen.
        Mouse edits arrive here once, from _on_drag at the release of the button (final=True); the layer's own data
        events are used only for changes made without the mouse (a deleted rectangle, a script)."""
        if self._busy or self._dragging or (not final and getattr(self.shapes, '_is_creating', False)):
            return
        pl = self._plane(); data = self.shapes.data
        if pl is None:
            return
        if len(data) == 0:
            self._redraw(); return
        h, (r, c) = pl; v = np.asarray(data[-1], float) + self.t      # the newest rectangle wins
        if np.ptp(v[:, r]) < 2 or np.ptp(v[:, c]) < 2:       # a click without a drag: keep the box as it was
            if redraw:
                self._redraw()
            return
        box = [list(b) for b in self.box]
        if self.turn is not None and self.turn['axis'] != h:
            # the box is turned in another view: here only its extent along the axis it is straight in can be changed
            a = self.turn['axis']; box[a] = [v[:, a].min() + 0.5, v[:, a].max() + 0.5]
            self.set_box(box, redraw=redraw, keep_turn=True)
            self.status(f'the box is turned in the {self.plane_name(a)} view: only its {AX[a]} range was changed here\n' + self.describe())
            return
        lo, hi = min(r, c), max(r, c)                # the turn is stored in (lower axis, higher axis) order
        centre, size, ang = rect_from_corners(v[:, [lo, hi]])
        # the same rectangle can be written with its sides swapped and the angle 90 degrees off: stay near the angle before
        prev = self.turn['angle'] if self.turn is not None else 0.0
        alt = ang - 90.0 if ang > 0 else ang + 90.0
        if abs(alt - prev) < abs(ang - prev):
            ang, size = alt, size[::-1]
        if min(abs(ang), abs(abs(ang) - 90.0)) < self.STRAIGHT:      # drawn new, or straight after the edit
            box[r] = [v[:, r].min() + 0.5, v[:, r].max() + 0.5]; box[c] = [v[:, c].min() + 0.5, v[:, c].max() + 0.5]
            self.set_box(box, redraw=redraw)
        else:
            self.set_turn(h, centre, size, ang, redraw=redraw)

    def plane_name(self, axis):
        return '-'.join(AX[t] for t in range(3) if t != axis)

    def set_turn(self, axis, centre, size, angle, redraw=True, quiet=False):
        """Turned box in the plane of the two axes other than `axis`; `box` becomes the straight box around it."""
        size = (max(float(size[0]), self.MIN), max(float(size[1]), self.MIN))
        self.turn = dict(axis=int(axis), centre=np.asarray(centre, float), size=size, angle=float(angle))
        q = rect_corners(centre, size, angle); rc = [t for t in range(3) if t != axis]
        box = [list(b) for b in self.box]
        for i, t in enumerate(rc):
            box[t] = [q[:, i].min() + 0.5, q[:, i].max() + 0.5]
        return self.set_box(box, redraw=redraw, keep_turn=True, quiet=quiet)

    def set_angle(self, angle):
        """Turn the box in the view on screen to `angle` degrees about its centre (0 = straight)."""
        pl = self._plane()
        if pl is None:
            self.status('switch to a 2D view to turn the box'); return None
        h = pl[0]
        if self.turn is not None and self.turn['axis'] != h:
            self.status(f'the box is already turned in the {self.plane_name(self.turn["axis"])} view; it can be turned in one view only. '
                        f'Go to that view, or set the angle to 0 there first')
            for f in self.listeners:
                f()
            return None
        rc = [t for t in range(3) if t != h]
        if self.turn is not None:
            centre, size = self.turn['centre'], self.turn['size']
        else:
            centre = [(self.box[t][0] + self.box[t][1] - 1) / 2.0 for t in rc]; size = [self.box[t][1] - self.box[t][0] for t in rc]
        angle = (float(angle) + 90.0) % 180.0 - 90.0
        if min(abs(angle), abs(abs(angle) - 90.0)) < self.STRAIGHT:
            if abs(angle) > 45:
                size = size[::-1]
            box = [list(b) for b in self.box]
            for i, t in enumerate(rc):
                box[t] = [centre[i] - size[i] / 2.0 + 0.5, centre[i] + size[i] / 2.0 + 0.5]
            return self.set_box(box)
        return self.set_turn(h, centre, size, angle)

    def set_box(self, box, quiet=False, redraw=True, keep_turn=False):
        """Straight box. A turned box is given up, unless keep_turn (then only the range along its straight axis
        and the straight box around it are taken from `box`)."""
        if not keep_turn:
            self.turn = None
        new = []
        for (a, b), n in zip(box, self.shape):
            a, b = sorted((int(np.floor(a + 0.5)), int(np.floor(b + 0.5))))
            a = min(max(a, 0), n - 1); b = min(max(b, a + 1), n)
            if b - a < self.MIN:                     # a click without a drag: keep a minimal, visible box
                b = min(a + self.MIN, n); a = max(b - self.MIN, 0)
            new.append([a, b])
        self.box = new
        if redraw:
            self._redraw()
        for f in self.listeners:
            f()
        if not quiet:
            self.status(self.describe())
        return new

    def set_limit(self, axis, end, value=None):
        """First (end=0) or last (end=1) slice of the box along `axis`; default value: where the slider stands."""
        p = int(round(float(self.v.dims.point[axis]))) if value is None else int(value)
        if self.turn is not None and axis != self.turn['axis']:
            self.status(f'the box is turned in the {self.plane_name(self.turn["axis"])} view: first and last slice can be set in that view only')
            return self.box
        box = [list(b) for b in self.box]
        box[axis][end] = p if end == 0 else p + 1
        if box[axis][0] >= box[axis][1]:             # the other end gives way
            box[axis][1 - end] = box[axis][end] + self.MIN if end == 0 else box[axis][end] - self.MIN
        return self.set_box(box, keep_turn=self.turn is not None)

    def set_ranges(self, box):
        """Numbers typed in the panel. For a turned box only the range along its straight axis can be typed."""
        if self.turn is None:
            return self.set_box(box)
        a = self.turn['axis']; new = [list(b) for b in self.box]; new[a] = list(box[a])
        changed_other = any(list(box[t]) != list(self.box[t]) for t in range(3) if t != a)
        out = self.set_box(new, keep_turn=True, quiet=changed_other)
        if changed_other:
            self.status(f'the box is turned: its {self.plane_name(a)} outline is changed by dragging it in that view or by the angle, not by these numbers')
        return out

    def hidden_axis(self):
        pl = self._plane(); return 0 if pl is None else pl[0]

    def fit_tissue(self, margin=24):
        b = tissue_box(self.ov, self.k, self.shape, margin)
        if b is None:
            self.status('nothing brighter than the background found'); return None
        return self.set_box(b)

    def reset(self):
        """Start again: box = whole scan, top view, rectangle tool."""
        self.v.dims.ndisplay = 2; self.v.dims.order = (0, 1, 2)
        self.shapes.mode = 'add_rectangle'; self.v.layers.selection.active = self.shapes
        try:
            self.v.reset_view()
        except Exception:
            pass
        return self.set_box([[0, n] for n in self.shape])

    # ---- output ---------------------------------------------------------------------------------------------------
    def size(self):
        return [b - a for a, b in self.box]

    def region(self, origin=(0, 0, 0)):
        """The turned box as the pipeline reads it (crop_region), or None; positions count from `origin`."""
        if self.turn is None:
            return None
        a = self.turn['axis']; rc = [t for t in range(3) if t != a]
        q = rect_corners(self.turn['centre'], self.turn['size'], self.turn['angle']) - [origin[rc[0]], origin[rc[1]]]
        return dict(axis=a, polygon=np.round(q, 2).tolist(), angle=round(self.turn['angle'], 2), size=[round(v, 2) for v in self.turn['size']])

    def describe(self):
        s = self.size(); n = int(np.prod(s)); tot = int(np.prod(self.shape)); bpv = np.dtype(self.raw.dtype).itemsize
        straight = (f'box {crop_string(self.box)}  =  {s[0]} x {s[1]} x {s[2]} voxels (z, y, x), {n * bpv / 1e9:.2f} GB, '
                    f'{100 * n / tot:.0f} % of the scan')
        if self.turn is None:
            return straight
        a = self.turn['axis']; su, sw = self.turn['size']; nt = su * sw * s[a]
        return (f'turned box: {su:.0f} x {sw:.0f} voxels in the {self.plane_name(a)} view, turned by {self.turn["angle"]:.1f} degrees, '
                f'{AX[a]} {self.box[a][0]}:{self.box[a][1]}; about {100 * nt / tot:.0f} % of the scan\nstraight box around it: ' + straight)

    def command(self):
        here = os.path.dirname(os.path.abspath(__file__))
        if self.turn is not None:                    # the outline does not fit into --crop: the crop file is the configuration file
            return f'bash {os.path.join(here, "run_all.sh")} {self.path} WORKDIR {self.out}'
        return f'bash {os.path.join(here, "run_all.sh")} {self.path} WORKDIR --crop {crop_string(self.box)}'

    def save(self):
        d = dict(crop=crop_string(self.box))
        if self.turn is not None:
            d['crop_region'] = self.region()
        json.dump(d, open(self.out, 'w'), indent=1)
        self.status(f'saved {self.out}\n{self.describe()}\nrun (add your other options, for example --tight-mask):\n  {self.command()}'
                    + ('\n(a turned box is given as the crop file in third place, not with --crop)' if self.turn is not None else ''))
        return self.out

    def save_tif(self, path=None):
        """The box as a TIFF of its own, written slice by slice."""
        import tifffile
        (z0, z1), (y0, y1), (x0, x1) = self.box
        path = path or os.path.splitext(self.path)[0] + f'_crop_z{z0}-{z1}_y{y0}-{y1}_x{x0}-{x1}.tif'
        shape = (z1 - z0, y1 - y0, x1 - x0); dt = np.dtype(self.raw.dtype)
        def planes():
            for z in range(z0, z1):
                yield np.ascontiguousarray(np.asarray(self.raw[z])[y0:y1, x0:x1])
        tifffile.imwrite(path, planes(), shape=shape, dtype=dt, bigtiff=int(np.prod(shape)) * dt.itemsize > 3.9e9,
                         photometric='minisblack', metadata=dict(axes='ZYX'))
        msg = (f'wrote {path} ({shape[0]} x {shape[1]} x {shape[2]} voxels). Its positions count from the corner of the box; '
               f'for the pipeline prefer the crop on the full scan, which keeps the calibration on the full scan')
        if self.turn is not None:                    # the straight box around the turned one, voxels unchanged, and a crop file for it
            side = os.path.splitext(path)[0] + '_crop.json'
            json.dump(dict(crop=crop_string([[0, n] for n in shape]), crop_region=self.region(origin=(z0, y0, x0))), open(side, 'w'), indent=1)
            msg += f'\nThe file holds the straight box around the turned box, with unchanged voxels. The turned outline for this file: {side}'
        self.status(msg)
        return path

    def status(self, msg):
        self.v.status = msg.splitlines()[0]; print(msg, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scan'); ap.add_argument('--factor', type=int, help='overview = every K-th voxel (default: longest side about 500)')
    ap.add_argument('--out', help='where the crop is saved (default: SCAN_crop.json beside the scan)')
    a = ap.parse_args(argv)
    import napari
    from magicgui import magicgui
    from magicgui.widgets import Container, SpinBox, FloatSpinBox, PushButton, Label
    v = napari.Viewer(title=f'crop: {os.path.basename(a.scan)}'); tool = CropTool(a.scan, v, a.factor, a.out)

    spins = [[SpinBox(min=0, max=n, step=1, label=f'{AX[i]} {"from" if e == 0 else "to"}') for e in (0, 1)] for i, n in enumerate(tool.shape)]
    info = Label(value='')
    angle = FloatSpinBox(min=-90.0, max=90.0, step=1.0, label='turn (degrees)')
    state = dict(busy=False)

    def show():
        state['busy'] = True
        for i in range(3):
            for e in (0, 1):
                spins[i][e].value = tool.box[i][e]
        s = tool.size(); n = int(np.prod(s))
        angle.value = 0.0 if tool.turn is None else tool.turn['angle']
        info.value = f'{s[0]} x {s[1]} x {s[2]} voxels\n{n * np.dtype(tool.raw.dtype).itemsize / 1e9:.2f} GB, {100 * n / np.prod(tool.shape):.0f} % of the scan'
        if tool.turn is not None:
            su, sw = tool.turn['size']
            info.value = (f'turned box, {tool.plane_name(tool.turn["axis"])} view:\n{su:.0f} x {sw:.0f} voxels\n'
                          f'numbers above: the straight box around it\n' + info.value)
        state['busy'] = False

    def typed(_=None):
        if not state['busy']:
            tool.set_ranges([[spins[i][0].value, spins[i][1].value] for i in range(3)])

    def turned(_=None):
        if not state['busy']:
            tool.set_angle(angle.value)
    angle.changed.connect(turned)
    for row in spins:
        for sp in row:
            sp.changed.connect(typed)
    tool.listeners.append(show); show()

    def button(text, fn):
        b = PushButton(text=text); b.changed.connect(lambda _=None: fn()); return b
    first = button('First slice = here', lambda: tool.set_limit(tool.hidden_axis(), 0))
    last = button('Last slice = here', lambda: tool.set_limit(tool.hidden_axis(), 1))
    panel = Container(widgets=[sp for row in spins for sp in row] + [
        angle, info, first, last, button('Fit to tissue', tool.fit_tissue), button('Reset (whole scan)', tool.reset),
        button('Save (Ctrl+S)', tool.save), button('Save cropped TIFF', tool.save_tif)])
    v.window.add_dock_widget(panel, area='right', name='crop box')
    v.bind_key('Control-s', lambda viewer: tool.save(), overwrite=True)
    napari.run()


if __name__ == '__main__':
    main()
