#!/usr/bin/env python
"""
proofread_napari.py - correct the cells of a package by hand (environment.yml).

    python proofread_napari.py PACKAGE [--napari-colours]       (PACKAGE from:  python s07_proofread.py export ...)

Colours: cells next to each other never get the same or a similar colour, so that two cells are not mistaken for one
(the cell numbers are not changed, only how they are shown). --napari-colours shows napari's own colours instead.

Pick cells with Shift + click (a yellow dot appears). Then use the buttons on the right, or the keys:
  M   merge the picked cells into the first one              (pieces of one cell)
  D   delete the picked cells                                (space that is not a cell)
  X   exclude / re-include the picked cells                  (real, but too uncertain to measure)
  S   split: pick TWO points inside ONE cell first           (two cells joined into one)
  C   clear the picks          U   undo the last correction
  N / P   next / previous cell on the review list (suspicious cells, most suspicious first)
  O   show the cells as outlines or filled
  V   show / hide the cells of the validation methods (only if the run was validated: s02b_validate.py)
  Ctrl+S  save: labels_corrected.tif, edits.json, excluded.csv
Picking and the keys work whichever layer is selected. The image is the scan at full resolution.
If the run was validated (s02b_validate.py), the cells of each validation method are loaded as outlines of one
colour in a layer named after the method, and the panel shows the verdicts for every picked cell. Those layers are
for looking only.
napari's own brush, eraser and fill also work on the layer "cells"; such edits are saved but not logged.
Afterwards:  python s07_proofread.py import --pkg PACKAGE
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import ndimage as ndi
import mregion


class ProofTool:
    def __init__(self, pkg_dir, viewer, colours=True):
        self.s = mregion.EditSession(pkg_dir); self.v = viewer; self.picks = []; self.dirty = False; self.i = -1
        self.unsaved = False; self.listeners = []; self.last = ''
        try:                                         # second segmentation of s02b_validate.py, if the run has one
            vfiles, vmsg = mregion.ensure_validation(pkg_dir)
        except Exception as e:
            vfiles, vmsg = [], f'validation not loaded ({e})'
        p = os.path.join(pkg_dir, 'review_list.csv')
        self.review = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
        self.image = viewer.add_image(self.s.signal, name='signal', colormap='gray')
        self.seconds = []; self.verdicts = {}                # layers of the validation methods; verdicts[method][cell] = (word, IoU)
        vcol = ('white', 'cyan', 'magenta', 'orange', 'lime')
        for i, (name, path) in enumerate(vfiles):
            import tifffile
            val = tifffile.imread(path)
            if val.shape != self.s.lab.shape:
                vmsg = f'the cells of {name} in the package have another size and are not shown'; continue
            lay = viewer.add_labels(val, name=name, opacity=1.0); lay.contour = 1; lay.editable = False
            try:                                     # one colour per method, so that they are not mistaken for the cells to correct
                from napari.utils.colormaps import DirectLabelColormap
                lay.colormap = DirectLabelColormap(color_dict={0: 'transparent', None: vcol[i % len(vcol)]})
            except Exception:
                pass
            self.seconds.append((name, lay, vcol[i % len(vcol)]))
        ca = os.path.join(pkg_dir, 'cells_auto.csv')
        if self.seconds and os.path.exists(ca) and self.s.pkg.source == 'auto':      # numbers of corrected cells differ from the automatic ones
            c = pd.read_csv(ca)
            for name, _, _ in self.seconds:
                if f'val_{name}' in c:
                    self.verdicts[name] = {int(k): (str(a_), float(i_)) for k, a_, i_ in zip(c.local_label, c[f'val_{name}'], c[f'val_{name}_iou']) if isinstance(a_, str)}
        self.vmsg = vmsg
        self.cells = viewer.add_labels(self.s.lab, name='cells', opacity=0.4)
        self.dots = viewer.add_points(np.zeros((0, 3)), name='picks', size=3, face_color='yellow')
        viewer.layers.selection.active = self.cells
        self.cidx = None                                     # cell -> index of its colour; None = napari's own colours
        if colours:
            try:
                idx, self.pal, self.cdist = mregion.neighbour_colours(self.s.lab)
                self.cidx = {int(k): int(idx[k]) for k in self.s.box if idx[k] >= 0}; self._show_colours()
            except Exception as e:
                self.cidx = None; print(f"cell colours: napari's own are used ({e})", flush=True)
        self.cells.events.paint.connect(self._painted)
        self.status(f'{len(self.s.box)} cells loaded ({self.s.pkg.source} labels); {len(self.review)} on the review list; '
                    + ('validation shown as outlines (V hides them): ' + ', '.join(f'{n} {col}' for n, _, col in self.seconds) if self.seconds else vmsg))

    def verdict(self, k):
        """What the validation methods say about cell k: one text per method that tested it."""
        out = []
        for name, _, _ in self.seconds:
            v = self.verdicts.get(name, {}).get(int(k))
            if v is not None and v[0] != 'not_tested':
                out.append(f'{name} {v[0]}' + (f' (IoU {v[1]:.2f})' if np.isfinite(v[1]) else ''))
        return ', '.join(out)

    def toggle_second(self):
        if not self.seconds:
            self.status(f'no validation to show: {self.vmsg}'); return
        on = not self.seconds[0][1].visible
        for _, lay, _ in self.seconds:
            lay.visible = on
        self.status('validation outlines ' + ('shown' if on else 'hidden'))

    def status(self, msg):
        self.v.status = msg; self.last = msg; print(msg, flush=True)
        for f in self.listeners:
            f()

    def _show_colours(self):
        from napari.utils.colormaps import DirectLabelColormap
        d = {k: np.append(self.pal[c], 1.0).astype(np.float32) for k, c in self.cidx.items()}
        d[0] = np.zeros(4, np.float32); d[None] = np.ones(4, np.float32)
        self.cells.colormap = DirectLabelColormap(color_dict=d)

    def _fix_colours(self, ids):
        """After a correction: new cells get a colour, and a cell that now touches one of its own colour gets another."""
        if self.cidx is None:
            return
        count = np.bincount(list(self.cidx.values()), minlength=len(self.pal)); changed = False
        for k in dict.fromkeys(int(i) for i in ids):
            if k not in self.s.box:
                continue
            sl = tuple(slice(max(q.start - 2, 0), q.stop + 2) for q in self.s.box[k]); sub = self.s.lab[sl]; own = sub == k
            if not own.any():
                continue
            near = np.unique(sub[ndi.binary_dilation(own, iterations=2) & ~own]).tolist()
            used = sorted({self.cidx[j] for j in near if j > 0 and j in self.cidx})
            if k not in self.cidx or self.cidx[k] in used:
                self.cidx[k] = mregion.pick_colour(self.cdist, used, count); count[self.cidx[k]] += 1; changed = True
        if changed:
            self._show_colours()

    def _painted(self, event=None):
        self.dirty = True; self.unsaved = True
        k = int(self.cells.selected_label)
        if self.cidx is not None and k > 0 and k not in self.cidx:       # a new number painted by hand: give it a colour now
            self.cidx[k] = mregion.pick_colour(self.cdist, [], np.bincount(list(self.cidx.values()), minlength=len(self.pal)))
            self._show_colours()

    def outlines(self):
        """Cells as outlines (the image stays visible inside them) or filled."""
        on = int(self.cells.contour) == 0
        self.cells.contour = 1 if on else 0; self.cells.opacity = 1.0 if on else 0.4
        self.status('cells shown as outlines' if on else 'cells shown filled')

    def _sync(self):
        if self.dirty:
            self.s.rescan(); self.dirty = False
            if self.cidx is not None:                        # cells drawn or changed by hand since the last correction
                k = int(self.cells.selected_label)
                self._fix_colours([j for j in self.s.box if j not in self.cidx] + ([k] if k in self.s.box else []))

    def pick(self, pos):
        idx = tuple(int(round(c)) for c in pos)
        if any(i < 0 or i >= n for i, n in zip(idx, self.s.lab.shape)):
            return 0
        k = int(self.s.lab[idx])
        if k == 0:
            self.status('no cell here'); return 0
        self.picks.append((k, idx)); self.dots.data = np.array([p for _, p in self.picks], float)
        self.status(f'picked cells: {[q for q, _ in self.picks]}'); return k

    def clear(self):
        self.picks = []; self.dots.data = np.zeros((0, 3))

    def clear_picks(self):
        self.clear(); self.status('picks cleared')

    def _done(self, msg):
        self.clear(); self.cells.refresh(); self.status(msg)

    def _run(self, fn):
        self._sync(); ids = [k for k, _ in self.picks]
        try:
            msg = fn(); self.unsaved = True
            if self.cidx is not None:
                self._fix_colours(ids + [j for j in self.s.box if j not in self.cidx])
            self._done(msg)
        except ValueError as e:
            self.status(f'not done: {e}')

    def merge(self):
        self._run(lambda: f'merged into cell {self.s.merge([k for k, _ in self.picks])}')

    def delete(self):
        self._run(lambda: (self.s.delete([k for k, _ in self.picks]), 'deleted')[1])

    def exclude(self):
        self._run(lambda: (self.s.exclude([k for k, _ in self.picks]), f'excluded cells now: {len(self.s.excluded)}')[1])

    def split(self):
        def go():
            if len(self.picks) != 2:
                raise ValueError('pick exactly two points inside one cell')
            return f'split: new cell {self.s.split(self.picks[0][0], self.picks[0][1], self.picks[1][1])}'
        self._run(go)

    def undo(self):
        self._sync(); sl = self.s._undo[-1][0] if self.s._undo else None
        ok = self.s.undo(); self.unsaved = self.unsaved or ok
        if ok and self.cidx is not None:                     # the cells that came back keep their colours unless they now clash
            self._fix_colours(np.unique(self.s.lab[sl]).tolist())
        self._done('undone' if ok else 'nothing to undo')

    def save(self):
        n = self.s.save(); self.unsaved = False; self.status(f'saved labels_corrected.tif ({len(self.s.box)} cells, {n} logged corrections, {len(self.s.excluded)} excluded)')

    def goto(self, step):
        if self.review.empty:
            self.status('review list is empty'); return None
        for _ in range(len(self.review)):
            self.i = (self.i + step) % len(self.review); r = self.review.iloc[self.i]
            if int(r.local_label) in self.s.box:
                c = (float(r.cz), float(r.cy), float(r.cx))
                self.v.dims.set_point(0, c[0]); self.v.camera.center = c; self.v.camera.zoom = max(self.v.camera.zoom, 6)
                self.cells.selected_label = int(r.local_label)
                self.status(f'review {self.i + 1}/{len(self.review)}: cell {int(r.local_label)} - {r.reason}'); return int(r.local_label)
        self.status('no cell of the review list is left'); return None


HELP = ('<b>1. Pick</b>: Shift + click inside a cell (yellow dot).<br>'
        '<b>2. Act</b> with a button or its key:<br>'
        '&nbsp;&nbsp;Merge: pick every piece of one cell<br>'
        '&nbsp;&nbsp;Split: pick two points inside one outline,<br>&nbsp;&nbsp;&nbsp;&nbsp;one in each real cell<br>'
        '&nbsp;&nbsp;Delete: the pick is not a cell (gap, air)<br>'
        '&nbsp;&nbsp;Exclude: a real cell, outline not trusted<br>&nbsp;&nbsp;&nbsp;&nbsp;(again = include)<br>'
        '<b>3. Next</b> jumps to the most suspicious cell.<br>'
        '<b>4. Save</b> often (Ctrl+S).')


def main(pkg_dir, colours=True):
    import napari
    from magicgui.widgets import Container, PushButton, Label
    v = napari.Viewer(title=f'clean-up: {pkg_dir}'); tool = ProofTool(pkg_dir, v, colours=colours)

    def on_click(viewer, event):                 # on the viewer: works whichever layer is selected
        if 'Shift' in event.modifiers:
            tool.pick(tool.cells.world_to_data(event.position))
    v.mouse_drag_callbacks.append(on_click)
    actions = (('m', 'Merge picked cells', tool.merge), ('s', 'Split (two points in one cell)', tool.split),
               ('d', 'Delete picked cells', tool.delete), ('x', 'Exclude / include picked', tool.exclude),
               ('c', 'Clear picks', tool.clear_picks), ('u', 'Undo', tool.undo),
               ('n', 'Next suspicious cell', lambda: tool.goto(1)), ('p', 'Previous suspicious cell', lambda: tool.goto(-1)),
               ('o', 'Outlines / filled', tool.outlines)) + ((('v', 'Validation on / off', tool.toggle_second),) if tool.seconds else ())
    for key, _, fn in actions:                   # a layer's own keys come before the viewer's, so bind everywhere
        for target in (v, tool.image, tool.cells, tool.dots) + tuple(lay for _, lay, _ in tool.seconds):
            target.bind_key(key, (lambda f: (lambda _target: f()))(fn), overwrite=True)
    v.bind_key('Control-s', lambda viewer: tool.save(), overwrite=True)

    def button(text, fn):
        b = PushButton(text=text); b.changed.connect(lambda _=None: fn()); return b
    picked = Label(value=''); state = Label(value=''); last = Label(value=''); second = Label(value='')

    def show():
        ids = [k for k, _ in tool.picks]
        picked.value = f'picked: {ids if ids else "nothing"}'
        if tool.seconds:
            said = [f'{k}: {tool.verdict(k)}' for k in dict.fromkeys(ids) if tool.verdict(k)]
            legend = 'validation: ' + ', '.join(f'{n} = {col}' for n, _, col in tool.seconds)
            second.value = legend + ('<br>' + '<br>'.join(said[:6]) if said else ('' if tool.verdicts else '<br>(verdicts are listed for automatic<br>cells, not for corrected ones)'))
        state.value = (f'{len(tool.s.box)} cells, {len(tool.s.excluded)} excluded, {len(tool.s.log)} corrections'
                       + (' - NOT SAVED' if tool.unsaved else ''))
        last.value = tool.last[:60]
    tool.listeners.append(show); show()
    panel = Container(widgets=[Label(value=HELP), picked] + ([second] if tool.seconds else []) + [button(f'{t}  ({k.upper()})', f) for k, t, f in actions]
                      + [button('Save  (Ctrl+S)', tool.save), state, last])
    v.window.add_dock_widget(panel, area='right', name='clean-up')
    napari.run()


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--napari-colours']
    if len(args) != 1 or args[0].startswith('--'):
        raise SystemExit(__doc__)
    main(args[0], colours='--napari-colours' not in sys.argv[1:])
