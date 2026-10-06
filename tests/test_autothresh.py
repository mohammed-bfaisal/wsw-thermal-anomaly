"""12.6 automatic threshold: our gMET equals a literal transcription of ROSCO's C loops; it separates bimodal data."""

import math

import numpy as np

from thermalanomaly.thermal.autothresh import auto_excess_threshold, gamma_lut, gmet_threshold


def rosco_gmet_reference(img):
    """Line-by-line transcription of nasa-jpl/ROSCO RockDetector/AH_Rocks.c::get_gMET_threshold (Apache-2.0)."""
    HISTLEN = 256
    hist = [0] * HISTLEN
    for v in np.asarray(img, np.uint8).ravel():
        hist[int(v)] += 1
    s = float(sum(hist))
    nhist = [h / s for h in hist]
    pT = [0.0] * HISTLEN
    pT[0] = nhist[0]
    for i in range(1, HISTLEN):
        pT[i] = pT[i - 1] + nhist[i]
    eps = np.finfo(float).tiny
    hB, hW = [0.0] * HISTLEN, [0.0] * HISTLEN
    for t in range(HISTLEN):
        if pT[t] > eps:
            hhB = 0.0
            for i in range(t + 1):
                if nhist[i] > eps:
                    hhB -= nhist[i] / pT[t] * math.log(nhist[i] / pT[t])
            hB[t] = hhB
        pTW = 1 - pT[t]
        if pTW > eps:
            hhW = 0.0
            for i in range(t + 1, HISTLEN):
                if nhist[i] > eps:
                    hhW -= nhist[i] / pTW * math.log(nhist[i] / pTW)
            hW[t] = hhW
    jmax, tmax = hB[0] + hW[0], 0
    for t in range(1, HISTLEN):
        j = hB[t] + hW[t]
        if j > jmax:
            jmax, tmax = j, t
    return tmax


def rosco_gamma_reference(gamma):
    out = []
    for i in range(256):
        v = int(i + 255.0 * math.pow(i / 255.0, 1.0 / gamma))
        out.append(min(v, 255))
    return out


def test_gmet_matches_reference_loop():
    rng = np.random.default_rng(0)
    for k in range(25):
        if k % 2:
            img = np.concatenate([rng.normal(60, 10, 600), rng.normal(180, 20, 168)])
        else:
            img = rng.integers(0, 256, 768)
        img = np.clip(img, 0, 255).astype(np.uint8).reshape(24, 32)
        assert gmet_threshold(img) == rosco_gmet_reference(img)


def test_gamma_lut_matches_reference():
    for g in (2.0, 5.0, 9.0):
        assert gamma_lut(g).tolist() == rosco_gamma_reference(g)


def test_auto_threshold_separates_bimodal():
    rng = np.random.default_rng(1)
    e = rng.normal(0, 0.4, (24, 32))
    e[5:8, 5:8] = 20 + rng.normal(0, 1, (3, 3))
    # Kapur/gMET with a 9-px hot class among 759 noise pixels places t in the noise tail (here at the 1.0 C
    # floor; noise reaches 1.24 C): every hot pixel is caught, a handful of isolated noise pixels too (removed later
    # by hysteresis seeds + min_pixels). With a floor at ~4 sigma the separation is exact.
    t = auto_excess_threshold(e)
    assert 1.0 <= t < 18
    assert (e[e > 10] >= t).all()
    assert ((e >= t) & (e < 10)).sum() <= 0.01 * e.size
    t4 = auto_excess_threshold(e, abs_min_excess_c=1.6)
    assert ((e >= t4) == (e > 10)).all()


def test_auto_threshold_floor_without_anomaly():
    e = np.random.default_rng(2).normal(0, 0.3, (24, 32))
    assert auto_excess_threshold(e, abs_min_excess_c=2.0) >= 2.0
