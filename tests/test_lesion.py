"""The lesion search on a phantom it can be checked against: a 10 mm sphere.

The fitted sphere has to come back exactly. The volume only roughly: the edge is
drawn 60% of the way from the background to the lesion, which on a sharp
phantom like this one sits a little inside the true surface (on the paper's
volumes it matches SWE_Processing to the voxel - checked against MATLAB).
"""
import numpy as np
from scipy import ndimage

from faster_fusion.core.lesion import find_lesion


def _phantom(cin, cbg=2.3, R=5.0, d=0.25, seed=0):
    z = 30 + np.arange(100) * d
    x = np.arange(96) * d
    y = np.arange(90) * d
    c = (z.mean(), x.mean(), y.mean())
    Z, X, Y = np.meshgrid(z, x, y, indexing="ij")
    ball = (Z - c[0]) ** 2 + (X - c[1]) ** 2 + (Y - c[2]) ** 2 <= R ** 2
    V = cbg + (cin - cbg) * ndimage.gaussian_filter(ball.astype(float), 0.6 / d)
    V += np.random.default_rng(seed).normal(0, 0.04, V.shape)
    return V, z, x, y, (4 / 3) * np.pi * R ** 3


def test_stiff_sphere():
    V, z, x, y, true = _phantom(3.5)
    L = find_lesion(V, z, x, y)
    assert L.ok and L.polarity == "stiff"
    assert 0.7 < L.volume_mm3 / true < 1.1
    assert abs(L.sws["value"] - 3.5) < 0.1
    assert abs(L.fitted["R"] - 5.0) < 0.2


def test_soft_sphere_and_nan_outside():
    V, z, x, y, true = _phantom(1.6)
    V[:, :8, :] = np.nan                       # not measured there
    L = find_lesion(V, z, x, y)
    assert L.ok and L.polarity == "soft"
    assert 0.7 < L.volume_mm3 / true < 1.1
    assert abs(L.sws["value"] - 1.6) < 0.1
    assert abs(L.fitted["R"] - 5.0) < 0.4


def test_reverberation_is_dropped():
    V, z, x, y, true = _phantom(3.5)
    V[:15, :, :] = 7.0                         # a fast slab above the lesion
    L = find_lesion(V, z, x, y)
    assert L.ok and L.reverb_fraction > 0.05
    assert 0.7 < L.volume_mm3 / true < 1.1
