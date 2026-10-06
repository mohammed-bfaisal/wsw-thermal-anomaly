"""12.9(c) background estimate vs a literal, loop-by-loop transcription of LEDAPS (NASA-IMPACT/espa-surface-
reflectance, Unlicense) ledaps/ledapsSrc/src/lndsr/clouds.c: cloud_detection_pass1 (clear-pixel sums per cell),
fill_cld_diags and interpol_clddiags_1pixel. The C code accumulates in float32; the transcription does too, so the
comparison tolerance (1e-4 C) is float32 rounding, not a model difference."""

import math

import numpy as np
import pytest

from thermalanomaly.thermal.background import FILL, fill_cells, grid_background, grid_cell_stats, interpolate_cells

f32 = np.float32


def ledaps_cell_mean(frame, clear, ch, cw):
    rows, cols = frame.shape
    nbrows, nbcols = (rows - 1) // ch + 1, (cols - 1) // cw + 1
    s = [[0.0] * nbcols for _ in range(nbrows)]
    n = [[0] * nbcols for _ in range(nbrows)]
    for il in range(rows):
        cld_row = il // ch
        for is_ in range(cols):
            if clear[il, is_]:
                s[cld_row][is_ // cw] += float(frame[il, is_])
                n[cld_row][is_ // cw] += 1
    return [[s[i][j] / n[i][j] if n[i][j] else FILL for j in range(nbcols)] for i in range(nbrows)]


def ledaps_fill(avg):
    a = [row[:] for row in avg]
    nbrows, nbcols = len(a), len(a[0])
    missing = [[a[i][j] == FILL for j in range(nbcols)] for i in range(nbrows)]
    count = sum(not m for row in missing for m in row)
    if count == 0:
        return a
    if count == 1:
        last = [a[i][j] for i in range(nbrows) for j in range(nbcols) if not missing[i][j]][0]
        return [[last] * nbcols for _ in range(nbrows)]
    for i in range(nbrows):
        for j in range(nbcols):
            for min_nb, max_distance in ((3, 4), (2, 6), (1, 10)):
                pas = 0
                while a[i][j] == FILL and pas < max_distance:
                    pas += 1
                    sumdist, sumt6, nn = f32(0), f32(0), 0
                    for k in range(i - pas, i + pas + 1):
                        if 0 <= k < nbrows:
                            for ll in range(j - pas, j + pas + 1):
                                if 0 <= ll < nbcols and not missing[k][ll]:
                                    dist = f32(math.sqrt((k - i) * (k - i) + (ll - j) * (ll - j)))
                                    sumdist = f32(sumdist + dist)
                                    sumt6 = f32(sumt6 + f32(dist * a[k][ll]))
                                    nn += 1
                    if nn >= min_nb and sumdist != 0:
                        a[i][j] = float(f32(sumt6 / sumdist))
    return a


def ledaps_interp(cells, il, is_, ch, cw):
    nbrows, nbcols = len(cells), len(cells[0])
    hh, hw = (ch + 1) >> 1, (cw + 1) >> 1
    gl = f32((il - hh) / ch)
    gs = f32((is_ - hw) / cw)
    l0 = int(gl)
    if l0 < 0:
        l0 = 0
    l2 = l0 + 1
    if l2 >= nbrows:
        l2 = nbrows - 1
        if l0 > 0:
            l0 -= 1
    s0 = int(gs)
    if s0 < 0:
        s0 = 0
    s1 = s0 + 1
    if s1 >= nbcols:
        s1 = nbcols - 1
        if s0 > 0:
            s0 -= 1
    dl, ds = f32(gl - l0), f32(gs - s0)
    w0 = f32((1 - dl) * (1 - ds))
    w1 = f32(1 - dl - w0)
    w2 = f32(1 - ds - w0)
    w3 = f32(ds - w1)
    v, sw, n = f32(0), f32(0), 0
    for (pl, ps), w in zip(((l0, s0), (l0, s1), (l2, s0), (l2, s1)), (w0, w1, w2, w3)):
        if cells[pl][ps] != FILL:
            n += 1
            sw = f32(sw + w)
            v = f32(v + f32(cells[pl][ps]) * w)
    if sw > 0 and n < 4:
        v = f32(v / sw)
    elif sw == 0:
        v = FILL
    return float(v)


@pytest.mark.parametrize("seed", range(12))
def test_grid_background_matches_ledaps_port(seed):
    rng = np.random.default_rng(seed)
    cell = [(8, 8), (6, 8), (4, 4)][seed % 3]
    f = 25 + rng.normal(0, 1.5, (24, 32)) + np.linspace(0, 3, 32)[None, :]
    clear = rng.random(f.shape) > rng.uniform(0.1, 0.8)
    if seed % 4 == 0:
        clear[:12, :16] = False                           # whole empty cells -> gap fill path
    avg, _, _ = grid_cell_stats(f, clear, cell)
    ref_avg = ledaps_cell_mean(f, clear, *cell)
    assert np.allclose(avg, np.array(ref_avg), atol=1e-9)
    filled = fill_cells(avg)
    ref_fill = ledaps_fill(ref_avg)
    assert np.allclose(filled, np.array(ref_fill), atol=1e-4)
    bg = interpolate_cells(filled, f.shape, cell)
    ref_bg = np.array([[ledaps_interp(ref_fill, i, j, *cell) for j in range(32)] for i in range(24)])
    assert np.allclose(bg, ref_bg, atol=1e-4)


def test_grid_background_recovers_smooth_field():
    yy, xx = np.mgrid[:24, :32]
    f = 20 + 0.1 * xx + 0.05 * yy
    hot = np.zeros(f.shape, bool)
    hot[10:13, 14:17] = True
    g = f.copy()
    g[hot] += 40
    bg, _ = grid_background(g, ~hot)
    assert np.abs(bg - f)[4:-4, 4:-4].max() < 0.5
