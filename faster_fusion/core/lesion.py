"""The SWE lesion: where it is, its boundary, its volume and its speed.

A port of SWE_Processing('lesion', R) - SWEISOLATELESION with its defaults, the
method the FASTER-AIR paper measured its lesion volumes with:

  1. REVERBERATION is found, not thresholded. A voxel of the smoothed speed over
     `reverb_hi` (5 m/s) seeds a patch; the patch is followed outwards through
     everything above the background's upper fence (median + 4 robust SDs of
     the lower half) and grown by `margin_mm` (1 mm). A stiff inclusion holds no
     seed, so none of it is taken.
  2. SMOOTH by `smooth_mm` (0.5 mm), a normalised convolution so the NaN outside
     the box does not bleed in.
  3. FIND THE LESION by a fit: a uniform sphere in a sloping background, seen
     through a Gaussian blur along each axis - twelve numbers fitted by least
     squares to the raw speeds within 13 mm of a seed. A softer and a stiffer
     sphere are both tried; the better fit is the lesion.
  4. THE BOUNDARY is the joined area `delta_pct` (60%) of the way from the LOCAL
     background (the fitted slope) to the lesion's own level (the extreme tenth
     inside the fitted sphere), holes filled.
  5. TRIM what sticks out through a neck narrower than `trim_mm` (6 mm).
  6. COUNT: volume = voxels x voxel volume; the speed is the median over the
     core, the lesion with `core_mm` (1 mm) eroded off its edge.

The array is depth x lateral x elevation, in m/s, NaN where nothing was
measured, with the millimetre position of every row, column and plane.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

S26 = np.ones((3, 3, 3), bool)


# ------------------------------------------------------------------ helpers
def _gauss(A, sig, mode):
    """imgaussfilt3: kernel 2*ceil(2*sigma)+1 wide."""
    sig = [float(s) for s in sig]
    rad = [int(np.ceil(2 * s)) for s in sig]
    return ndi.gaussian_filter(A, sig, mode=mode, cval=0.0, radius=rad)


def smooth_nan(V, valid, mm, d):
    if not mm > 0:
        return V.copy()
    sig = [mm / d[0], mm / d[1], mm / d[2]]
    F = np.where(valid, V, 0.0)
    num = _gauss(F, sig, "nearest")
    den = _gauss(valid.astype(float), sig, "nearest")
    Vs = num / np.maximum(den, np.finfo(float).eps)
    Vs[~valid] = np.nan
    return Vs


def ball_se(r_mm, d):
    rz, rx, ry = (max(1, int(np.round(r_mm / di))) for di in d)
    Z, X, Y = np.meshgrid(np.arange(-rz, rz + 1), np.arange(-rx, rx + 1), np.arange(-ry, ry + 1),
                          indexing="ij")
    return (Z * d[0]) ** 2 + (X * d[1]) ** 2 + (Y * d[2]) ** 2 <= r_mm ** 2


def box_size(r_mm, d):
    return tuple(2 * max(1, int(np.round(r_mm / di))) + 1 for di in d)


def _erode(M, se):
    return ndi.binary_erosion(M, se, border_value=1)     # MATLAB pads a binary erosion with 1


def _open(M, se):
    return ndi.binary_dilation(_erode(M, se), se)


def _dilate_box(M, size):
    return ndi.maximum_filter(M.astype(np.uint8), size=size, mode="constant", cval=0).astype(bool)


def fill_holes3(M):
    """Fill in 3-D, then in every plane along each axis, then in 3-D again."""
    M = ndi.binary_fill_holes(M, S26)
    for k in range(M.shape[2]):
        M[:, :, k] = ndi.binary_fill_holes(M[:, :, k])
    for k in range(M.shape[1]):
        M[:, k, :] = ndi.binary_fill_holes(M[:, k, :])
    for k in range(M.shape[0]):
        M[k, :, :] = ndi.binary_fill_holes(M[k, :, :])
    return ndi.binary_fill_holes(M, S26)


def prctile(v, p):
    return float(np.percentile(np.asarray(v, float), p, method="hazen"))


def pop_stats(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    s = {"n": int(v.size)}
    if v.size == 0:
        s.update(median=np.nan, mean=np.nan, std=np.nan, p25=np.nan, p75=np.nan, min=np.nan, max=np.nan)
        return s
    s.update(median=float(np.median(v)), mean=float(v.mean()), std=float(v.std(ddof=1)) if v.size > 1 else 0.0,
             p25=prctile(v, 25), p75=prctile(v, 75), min=float(v.min()), max=float(v.max()))
    return s


def _resize_nearest(M, n):
    """imresize3(M, n, 'nearest')."""
    idx = []
    for a in range(3):
        sc = M.shape[a] / n[a]
        i = np.floor((np.arange(n[a]) + 0.5) * sc).astype(int)
        idx.append(np.clip(i, 0, M.shape[a] - 1))
    return M[np.ix_(*idx)]


def open_by_ball(M, r, d):
    s = max(d)
    n = [max(2, int(np.round((M.shape[a] - 1) * d[a] / s)) + 1) for a in range(3)]
    Mi = _resize_nearest(M, n)
    E = ndi.distance_transform_edt(Mi) * s > r
    O = (ndi.distance_transform_edt(~E) * s <= r) & Mi
    return _resize_nearest(O, M.shape) & M


# ------------------------------------------------------------------ the sphere
def lesion_seed(Vs, valid, soft, z, x, y, d):
    A = Vs.copy()
    A[~valid] = np.median(Vs[valid])
    S = _gauss(A, [2.5 / di for di in d], "nearest")
    n = tuple(2 * max(1, int(np.round(3 / di))) + 1 for di in d)
    inner = _erode(valid, np.ones(n, bool))
    if not inner.any():
        inner = valid
    if soft:
        S[~inner] = np.inf
        k = np.argmin(S)
    else:
        S[~inner] = -np.inf
        k = np.argmax(S)
    iz, ix, iy = np.unravel_index(k, S.shape)
    return np.array([z[iz], x[ix], y[iy]])


def sphere_fit(V, valid, c0, z, x, y, d, max_it=400, p_start=None):
    box = 13.0
    st = [max(1, int(np.round(0.42 / di))) for di in d]
    iz = np.flatnonzero(np.abs(z - c0[0]) <= box)[::st[0]]
    ix = np.flatnonzero(np.abs(x - c0[1]) <= box)[::st[1]]
    iy = np.flatnonzero(np.abs(y - c0[2]) <= box)[::st[2]]
    D = V[np.ix_(iz, ix, iy)]
    okD = valid[np.ix_(iz, ix, iy)]
    h = np.array(d) * np.array(st)
    Z, X, Y = np.meshgrid(z[iz], x[ix], y[iy], indexing="ij")
    r0 = np.sqrt((Z - c0[0]) ** 2 + (X - c0[1]) ** 2 + (Y - c0[2]) ** 2)
    med = np.median(D[okD])
    a = D[okD & (r0 < 2.5)]
    b = D[okD & (r0 > 8)]
    cin0 = np.median(a) if a.size else med
    cbg0 = np.median(b) if b.size else med
    far = okD & (r0 > 8)
    g0 = np.zeros(3)
    if far.sum() > 50:
        A = np.c_[np.ones(far.sum()), Z[far] - c0[0], X[far] - c0[1], Y[far] - c0[2]]
        q = np.linalg.lstsq(A, D[far].astype(float), rcond=None)[0]
        cbg0 = q[0]
        g0 = np.clip(q[1:4], -0.19, 0.19)
    p0 = np.r_[c0, 4, cin0, cbg0, 1, 1, 1, g0]
    lb = np.r_[c0 - 5, 1.5, 0.3, 0.3, 0.2, 0.2, 0.2, -0.2, -0.2, -0.2]
    ub = np.r_[c0 + 5, 12, 9, 9, 5, 5, 5, 0.2, 0.2, 0.2]
    if p_start is not None:
        p0 = np.minimum(np.maximum(p_start, lb), ub)
    p0 = np.minimum(np.maximum(p0, lb + 1e-9), ub - 1e-9)
    Dok = D[okD].astype(float)
    Zc, Xc, Yc = Z - c0[0], X - c0[1], Y - c0[2]
    hm = h.mean()

    def resid(p):
        dist = np.sqrt((Z - p[0]) ** 2 + (X - p[1]) ** 2 + (Y - p[2]) ** 2)
        occ = np.clip((p[3] - dist) / hm + 0.5, 0, 1)
        bl = _gauss(occ, np.maximum(p[6:9] / h, 0.3), "constant")
        bg = p[5] + p[9] * Zc + p[10] * Xc + p[11] * Yc
        return bg[okD] + (p[4] - p[5]) * bl[okD] - Dok

    sol = least_squares(resid, p0, bounds=(lb, ub), method="trf", ftol=1e-8, xtol=1e-7,
                        max_nfev=max_it)
    p = sol.x
    r = resid(p)
    F = {"c": p[0:3].copy(), "R": float(p[3]), "cin": float(p[4]), "cbg": float(p[5]),
         "sig": p[6:9].copy(), "g": p[9:12].copy(), "rms": float(np.sqrt(np.mean(r ** 2))),
         "seed": np.asarray(c0, float), "n": int(r.size), "p": p.copy()}
    F["cbg0"] = F["cbg"]
    F["cbg"] = float(F["cbg0"] + F["g"] @ (F["c"] - F["seed"]))
    return F


def background_map(F, z, x, y):
    return (F["cbg0"] + F["g"][0] * (z[:, None, None] - F["seed"][0])
            + F["g"][1] * (x[None, :, None] - F["seed"][1])
            + F["g"][2] * (y[None, None, :] - F["seed"][2]))


def trim_protrusions(mask, width, c, Rfit, z, x, y, d):
    T = {"width": 0.0, "removed_mm3": 0.0, "pieces": 0}
    if not width or not width > 0 or not mask.any():
        return mask, T
    r = min(width / 2, Rfit / 2)
    T["width"] = 2 * r
    iz, ix, iy = np.nonzero(mask)
    pad = [int(np.ceil((r + 1) / di)) + 1 for di in d]
    rz = slice(max(0, iz.min() - pad[0]), min(mask.shape[0], iz.max() + pad[0] + 1))
    rx = slice(max(0, ix.min() - pad[1]), min(mask.shape[1], ix.max() + pad[1] + 1))
    ry = slice(max(0, iy.min() - pad[2]), min(mask.shape[2], iy.max() + pad[2] + 1))
    M = mask[rz, rx, ry]
    O = open_by_ball(M, r, d)
    lab, n = ndi.label(O, S26)
    if n == 0:
        return mask, T
    kz = np.argmin(np.abs(z[rz] - c[0])); kx = np.argmin(np.abs(x[rx] - c[1])); ky = np.argmin(np.abs(y[ry] - c[2]))
    k = lab[kz, kx, ky]
    if k == 0:
        k = 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
    keep = lab == k
    keep = M & ndi.binary_dilation(keep, ball_se(0.5, d))
    keep = fill_holes3(keep) & M
    _, T["pieces"] = ndi.label(M & ~keep, S26)
    T["removed_mm3"] = float((M.sum() - keep.sum()) * np.prod(d))
    mask = mask.copy()
    mask[rz, rx, ry] = keep
    return mask, T


def principal_axes(P):
    if P.shape[0] < 4:
        return np.full(3, np.nan)
    e = np.sort(np.linalg.eigvalsh(np.cov(P.T)))[::-1]
    return 4 * np.sqrt(np.maximum(e, 0))


# ------------------------------------------------------------------ the search
@dataclass
class Lesion:
    ok: bool = False
    note: str = ""
    mask: Optional[np.ndarray] = None          # on the cropped grid below
    z: Optional[np.ndarray] = None
    x: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None
    crop: tuple = ()                           # slices of the input this grid is
    polarity: str = ""
    volume_mm3: float = float("nan")
    diameter_mm: float = float("nan")
    centroid_mm: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    extent_mm: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    axes_mm: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    touches_edge: bool = False
    sws: dict = field(default_factory=dict)    # median over the core, mean, std, ...
    inside: dict = field(default_factory=dict)
    background: float = float("nan")           # the local background the edge was measured from
    lesion_level: float = float("nan")
    delta_v: float = float("nan")
    threshold: float = float("nan")
    fitted: dict = field(default_factory=dict)
    reverb_fraction: float = 0.0
    trim: dict = field(default_factory=dict)
    untrimmed: Optional[np.ndarray] = None
    leak: bool = False
    fit_text: str = ""


def find_lesion(vel, z, x, y, polarity="auto", reverb_hi=5.0, margin_mm=1.0, smooth_mm=0.5,
                delta_pct=60.0, trim_mm=6.0, core_mm=1.0, say: Callable[[str], None] = None,
                progress: Callable[[float, str], None] = None) -> Lesion:
    """Isolate the inclusion in a shear-wave speed volume.

    vel      depth x lateral x elevation, m/s, NaN where not measured
    z, x, y  millimetre position of each index along those axes
    polarity 'auto', 'stiff' or 'soft'
    """
    say = say or (lambda s: None)
    progress = progress or (lambda f, s: None)
    V0 = np.asarray(vel, float)
    z, x, y = (np.asarray(a, float).ravel() for a in (z, x, y))
    valid0 = ~np.isnan(V0)
    L = Lesion()
    if not valid0.any():
        L.note = "The volume has no measured voxels."
        return L
    # crop to the measured box, as SWE_Processing reads a volume file
    nzs = [np.flatnonzero(valid0.any(axis=tuple(b for b in range(3) if b != a))) for a in range(3)]
    crop = tuple(slice(n[0], n[-1] + 1) for n in nzs)
    V = V0[crop].copy()
    Vraw = V.copy()
    z, x, y = z[crop[0]], x[crop[1]], y[crop[2]]
    L.z, L.x, L.y, L.crop = z, x, y, crop
    d = [float(np.median(np.diff(a))) if a.size > 1 else 1.0 for a in (z, x, y)]
    vox = float(np.prod(d))
    valid = ~np.isnan(V)
    nvalid0 = valid.sum()

    # 1. reverberation
    progress(0.05, "Finding reverberation")
    if np.isfinite(reverb_hi):
        Vd = smooth_nan(V, valid, smooth_mm, d)
        seed = valid & (Vd > reverb_hi)
        if seed.any():
            dv = Vd[valid]
            med = np.median(dv)
            lo = dv[dv < med]
            madLo = 1.4826 * np.median(med - lo) if lo.size else 0.0
            if not madLo > 0:
                madLo = 1.4826 * np.median(np.abs(dv - med))
            grow = min(med + 4 * madLo, reverb_hi)
            patch = ndi.binary_propagation(seed, S26, mask=valid & (Vd > grow))
            _, npatch = ndi.label(patch, S26)
            if margin_mm > 0:
                patch = ndi.binary_dilation(patch, ball_se(margin_mm, d))
            rej = patch & valid
            V[rej] = np.nan
            valid = ~np.isnan(V)
            L.reverb_fraction = float(rej.sum() / nvalid0)
            say(f"reverberation: {seed.sum()} voxels over {reverb_hi:.2f} m/s seeded {npatch} patch(es), "
                f"followed down to {grow:.2f} m/s and out by {margin_mm:.2f} mm: "
                f"{100 * L.reverb_fraction:.1f}% of the box dropped")
            if not valid.any():
                L.note = "Nothing was left after the reverberation was taken out."
                return L

    # 2. smooth
    progress(0.12, "Smoothing")
    Vs = smooth_nan(V, valid, smooth_mm, d)

    # 3. the blurred-sphere fit, both ways round
    F = []
    for k, pol in enumerate(("soft", "stiff")):
        progress(0.15 + 0.2 * k, f"Fitting a {'softer' if pol == 'soft' else 'stiffer'} sphere")
        soft = pol == "soft"
        s0 = lesion_seed(Vs, valid, soft, z, x, y, d)
        Fk = sphere_fit(V, valid, s0, z, x, y, d, 25)
        Fk["polarity"] = pol
        Fk["consistent"] = (Fk["cin"] < Fk["cbg"]) == soft
        F.append(Fk)
    cand = [i for i, f in enumerate(F) if f["consistent"] and (polarity == "auto" or f["polarity"] == polarity)]
    if cand:
        j = min(cand, key=lambda i: F[i]["rms"])
        progress(0.55, "Refining the fit")
        Fj = sphere_fit(V, valid, F[j]["seed"], z, x, y, d, 400, F[j]["p"])
        Fj["polarity"] = F[j]["polarity"]
        Fj["consistent"] = (Fj["cin"] < Fj["cbg"]) == (Fj["polarity"] == "soft")
        if Fj["consistent"]:
            F[j] = Fj
    good = [f for f in F if f["consistent"] and (polarity == "auto" or f["polarity"] == polarity)]
    if not good:
        L.note = "No sphere fits: nothing comes out different from the background it sits in."
        return L
    best = min(good, key=lambda f: f["rms"])
    other = [f for f in F if f["polarity"] != best["polarity"]]
    rms_other = other[0]["rms"] if other and other[0]["consistent"] else np.nan
    slow = best["polarity"] == "soft"
    L.polarity = best["polarity"]
    L.fitted = {k: v for k, v in best.items() if k != "consistent"}
    L.fitted["rmsOther"] = rms_other
    L.fitted["cnr"] = abs(best["cin"] - best["cbg"]) / best["rms"]
    say(f"blurred-sphere fit: {'SOFTER' if slow else 'STIFFER'}, {2 * best['R']:.2f} mm across, inside "
        f"{best['cin']:.3f} m/s against {best['cbg']:.3f}; blur {best['sig'][0]:.2f} / {best['sig'][1]:.2f} / "
        f"{best['sig'][2]:.2f} mm, residual {best['rms']:.3f}, CNR {L.fitted['cnr']:.1f}")
    if L.fitted["cnr"] < 3:
        L.note = (f"The sphere stands only {L.fitted['cnr']:.1f} residuals clear of its background: "
                  "its size and speed are not to be leaned on.")

    # 4. the boundary: the joined area DeltaPct of the way from the local background
    progress(0.75, "Drawing the boundary")
    c = best["c"]
    dist2 = ((z[:, None, None] - c[0]) ** 2 + (x[None, :, None] - c[1]) ** 2
             + (y[None, None, :] - c[2]) ** 2)
    Rf = best["R"]
    shell = valid & (dist2 >= (Rf + 2) ** 2) & (dist2 <= (Rf + 7) ** 2)
    B = background_map(best, z, x, y)
    inS = valid & (dist2 <= Rf ** 2)
    bg = float(np.median(B[inS]))
    lev = prctile(Vs[inS], 10 if slow else 90)
    contrast = abs(lev - bg)
    sv = V[shell] - B[shell]
    sv = sv[np.isfinite(sv)]
    spread = 1.4826 * np.median(np.abs(sv - np.median(sv))) if sv.size else best["rms"]
    dv = delta_pct / 100 * contrast
    L.background, L.lesion_level, L.delta_v = bg, lev, dv
    L.threshold = bg + (-dv if slow else dv)
    L.fit_text = (f"the area {delta_pct:g}% of the way from the local background ({bg:.3f} m/s) to the "
                  f"lesion ({lev:.3f} m/s): {dv:.2f} m/s {'below' if slow else 'above'} it")
    with np.errstate(invalid="ignore"):
        cmask = valid & ((Vs <= B - dv) if slow else (Vs >= B + dv))
    cmask = _open(cmask, ball_se(max(smooth_mm, min(d)), d))
    lab, n = ndi.label(cmask, S26)
    mask = None
    if n:
        kz, kx, ky = np.argmin(np.abs(z - c[0])), np.argmin(np.abs(x - c[1])), np.argmin(np.abs(y - c[2]))
        k = lab[kz, kx, ky]
        if k == 0:
            dk = ndi.minimum(dist2, lab, np.arange(1, n + 1))
            j = int(np.argmin(dk))
            if np.sqrt(dk[j]) <= Rf:
                k = j + 1
        if k:
            mask = fill_holes3(lab == k) & valid
            L.untrimmed = mask.copy()
            progress(0.85, "Trimming protrusions")
            mask, L.trim = trim_protrusions(mask, trim_mm, c, Rf, z, x, y, d)
            if L.trim["removed_mm3"] > 0:
                L.fit_text += (f"; {L.trim['removed_mm3']:.0f} mm3 cut off through a neck under "
                               f"{L.trim['width']:.1f} mm")
    if mask is None or not mask.any():
        reached = np.nanmin(Vs[inS]) if slow else np.nanmax(Vs[inS])
        L.note = (f"Nothing round the lesion is {dv:.2f} m/s {'below' if slow else 'above'} the background "
                  f"({bg:.3f} m/s): it only reaches {reached:.3f} m/s.")
        return L
    reach = np.sqrt(dist2[mask].max())
    if reach > max(2.5 * Rf, Rf + 8):
        L.leak = True
        L.note = f"The area runs {reach:.0f} mm from the lesion's centre - out into the background."
    elif dv < spread:
        L.leak = True
        L.note = (f"A difference of {dv:.2f} m/s is inside the background's own scatter ({spread:.2f} m/s), "
                  "so the edge follows noise.")

    # 5. what it is
    progress(0.92, "Counting the voxels")
    L.mask = mask
    L.volume_mm3 = float(mask.sum() * vox)
    L.diameter_mm = 2 * (3 * L.volume_mm3 / (4 * np.pi)) ** (1 / 3)
    iz, ix, iy = np.nonzero(mask)
    P = np.c_[z[iz], x[ix], y[iy]]
    L.centroid_mm = P.mean(axis=0)
    L.extent_mm = np.ptp(P, axis=0) + np.array(d)
    L.axes_mm = principal_axes(P)
    L.touches_edge = bool(iz.min() == 0 or ix.min() == 0 or iy.min() == 0 or iz.max() == mask.shape[0] - 1
                          or ix.max() == mask.shape[1] - 1 or iy.max() == mask.shape[2] - 1)
    L.inside = pop_stats(Vraw[mask & valid])
    core = _erode(mask, ball_se(core_mm, d)) & valid
    basis = f"core, {core_mm:g} mm in"
    if core.sum() < 50:
        core, basis = mask & valid, "whole lesion"
    L.sws = pop_stats(Vraw[core])
    L.sws.update(value=L.sws["median"], E_kPa=3 * L.sws["median"] ** 2, basis=basis, core_mm=core_mm,
                 whole=L.inside["median"], background=bg, ratio=L.sws["median"] / bg if bg > 0 else np.nan,
                 voxels=int(mask.sum()))
    L.ok = True
    say(f"lesion {L.volume_mm3:.1f} mm3 ({mask.sum()} voxels), sphere-equivalent {L.diameter_mm:.2f} mm; "
        f"speed {L.sws['value']:.3f} +- {L.sws['std']:.3f} m/s over the {basis}")
    progress(1.0, "Done")
    return L
