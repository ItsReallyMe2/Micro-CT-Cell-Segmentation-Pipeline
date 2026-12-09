#!/usr/bin/env python
"""
proofread_napari.py - correct the cells of a package by hand (needs napari:  pip install "napari[all]").

    python proofread_napari.py PACKAGE        (PACKAGE from:  python s07_proofread.py export ...)

Pick cells with Shift + click (a yellow dot appears). Then press, with the mouse over the image:
  M   merge the picked cells into the first one              (pieces of one cell)
  D   delete the picked cells                                (space that is not a cell)
  X   exclude / re-include the picked cells                  (real, but too uncertain to measure)
  S   split: pick TWO points inside ONE cell first           (two cells joined into one)
  C   clear the picks          U   undo the last correction
  N / P   next / previous cell on the review list (suspicious cells, most suspicious first)
  Ctrl+S  save: labels_corrected.tif, edits.json, excluded.csv
napari's own brush, eraser and fill also work on the layer "cells"; such edits are saved but not logged.
Afterwards:  python s07_proofread.py import --pkg PACKAGE
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import mregion


class ProofTool:
    def __init__(self, pkg_dir, viewer):
        self.s = mregion.EditSession(pkg_dir); self.v = viewer; self.picks = []; self.dirty = False; self.i = -1
        p = os.path.join(pkg_dir, 'review_list.csv')
        self.review = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
        self.image = viewer.add_image(self.s.signal, name='signal', colormap='gray')
        self.cells = viewer.add_labels(self.s.lab, name='cells', opacity=0.4)
        self.dots = viewer.add_points(np.zeros((0, 3)), name='picks', size=3, face_color='yellow')
        viewer.layers.selection.active = self.cells
        self.cells.events.paint.connect(lambda e: setattr(self, 'dirty', True))
        self.status(f'{len(self.s.box)} cells loaded ({self.s.pkg.source} labels); {len(self.review)} on the review list')

    def status(self, msg):
        self.v.status = msg; print(msg, flush=True)

    def _sync(self):
        if self.dirty:
            self.s.rescan(); self.dirty = False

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

    def _done(self, msg):
        self.clear(); self.cells.refresh(); self.status(msg)

    def _run(self, fn):
        self._sync()
        try:
            self._done(fn())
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
        self._sync(); ok = self.s.undo(); self._done('undone' if ok else 'nothing to undo')

    def save(self):
        n = self.s.save(); self.status(f'saved labels_corrected.tif ({len(self.s.box)} cells, {n} logged corrections, {len(self.s.excluded)} excluded)')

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


def main(pkg_dir):
    import napari
    v = napari.Viewer(title=f'clean-up: {pkg_dir}'); tool = ProofTool(pkg_dir, v)

    def on_click(layer, event):
        if 'Shift' in event.modifiers:
            tool.pick(layer.world_to_data(event.position))
    tool.cells.mouse_drag_callbacks.append(on_click)
    for key, fn in (('m', tool.merge), ('d', tool.delete), ('x', tool.exclude), ('s', tool.split), ('c', tool.clear), ('u', tool.undo),
                    ('n', lambda: tool.goto(1)), ('p', lambda: tool.goto(-1))):
        tool.cells.bind_key(key, (lambda f: (lambda layer: f()))(fn), overwrite=True)
    v.bind_key('Control-s', lambda viewer: tool.save(), overwrite=True)
    napari.run()


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
