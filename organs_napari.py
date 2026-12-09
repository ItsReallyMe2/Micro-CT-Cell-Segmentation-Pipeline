#!/usr/bin/env python
"""
organs_napari.py - mark organs by hand on a quarter-resolution overview (needs napari:  pip install "napari[all]").

    python organs_napari.py KITDIR          (KITDIR from:  python s06_organs.py prepare --work WORKDIR)

How to work
  1. Select the layer "strokes" and napari's brush. The label number in the layer controls is the organ number.
  2. Paint a rough stroke INSIDE one organ, in a few slices. One number per organ.
  3. Type a name in the panel on the right and press "Name current label" (for example SAM, bud_3, bud_3/sepal, stem).
     Use the name  other  for tissue you do not need.
  4. Press G (or the Grow button): every stroke expands until it meets the others. Check the layer "organs".
  5. Not right? Add strokes (also close to where a border should be) and grow again.
  6. Ctrl+S (or Save) writes strokes.npz and names.json into KITDIR.
  A  with the mouse over a faint automatic piece: accept that piece as the current organ.
Afterwards:  python s06_organs.py apply --work WORKDIR --kit KITDIR
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage as ndi
import mregion


class OrganTool:
    def __init__(self, kit, viewer):
        self.kit = kit; self.v = viewer
        self.ov = np.load(os.path.join(kit, 'overview4.npy')); self.t4 = np.load(os.path.join(kit, 'tissue4.npy')) > 0
        self.d4 = np.load(os.path.join(kit, 'depth4_smooth.npy')).astype(np.float32)
        s = self.ov.shape; fit = lambda a: np.pad(a, [(0, max(n - m, 0)) for n, m in zip(s, a.shape)])[:s[0], :s[1], :s[2]]
        self.t4 = fit(self.t4); self.d4 = fit(self.d4); self.auto = fit(np.load(os.path.join(kit, 'organ4.npy')))
        strokes, self.names = mregion.load_strokes(kit, s)
        self.image = viewer.add_image(self.ov, name='overview (1/4)', colormap='gray')
        self.pieces = viewer.add_labels(self.auto.astype(np.int32), name='automatic pieces', opacity=0.2)
        self.organs = viewer.add_labels(np.zeros(s, np.int32), name='organs', opacity=0.45)
        self.strokes = viewer.add_labels(strokes.astype(np.int32), name='strokes', opacity=0.9)
        self.strokes.brush_size = 4; self.strokes.mode = 'paint'; viewer.layers.selection.active = self.strokes
        if strokes.any():
            self.grow()

    def set_name(self, name, label=None):
        k = int(self.strokes.selected_label if label is None else label)
        self.names[k] = name.strip() or f'organ_{k}'; self.status(f'label {k} = {self.names[k]}'); return k

    def accept_piece(self, pos):
        idx = tuple(int(round(c)) for c in pos)
        if any(i < 0 or i >= n for i, n in zip(idx, self.auto.shape)) or self.auto[idx] == 0:
            self.status('no automatic piece under the cursor'); return 0
        piece = self.auto == self.auto[idx]
        core = piece & (self.d4 >= 0.5 * self.d4[piece].max())          # the core only, so borders stay free to move
        self.strokes.data[core] = self.strokes.selected_label; self.strokes.refresh()
        self.status(f'automatic piece {int(self.auto[idx])} accepted as label {self.strokes.selected_label}'); return int(core.sum())

    def grow(self):
        org = mregion.grow_organs(np.asarray(self.strokes.data), self.t4, self.d4)
        self.organs.data = org.astype(np.int32)
        n = len(np.unique(org)) - 1
        self.status(f'{n} organs grown; {100 * (org > 0).sum() / max(self.t4.sum(), 1):.1f} % of the tissue assigned'); return org

    def save(self):
        mregion.save_strokes(self.kit, np.asarray(self.strokes.data).astype(np.uint16), self.names)
        self.status(f'saved strokes.npz and names.json in {self.kit}')

    def status(self, msg):
        self.v.status = msg; print(msg, flush=True)


def main(kit):
    import napari
    from magicgui import magicgui
    v = napari.Viewer(title=f'organ selection: {kit}'); tool = OrganTool(kit, v)

    @magicgui(call_button='Name current label', name={'label': 'organ name'})
    def namer(name: str = ''):
        tool.set_name(name)

    @magicgui(call_button='Grow (G)')
    def grow():
        tool.grow()

    @magicgui(call_button='Save (Ctrl+S)')
    def save():
        tool.save()
    for w in (namer, grow, save):
        v.window.add_dock_widget(w, area='right')
    tool.strokes.bind_key('g', lambda layer: tool.grow(), overwrite=True)
    tool.strokes.bind_key('a', lambda layer: tool.accept_piece(tool.strokes.world_to_data(v.cursor.position)), overwrite=True)
    v.bind_key('Control-s', lambda viewer: tool.save(), overwrite=True)
    napari.run()


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
