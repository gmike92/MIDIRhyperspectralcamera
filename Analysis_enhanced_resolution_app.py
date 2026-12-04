#%% ENHANCED SPECTRAL RESOLUTION - analysis app
"""
Graphical version of Analysis_enhanced_resolution_symmetric.py, same workflow:

  1. Traces   : load the lock-in scans (CSV), tick the ones to use (only the
                positive delays: none, none (3), 6 mm, 6 mm (3) ... or also
                the "_neg" scans) and look at them with the same tools as
                laser_trace_viewer (overlay / grid, baseline, normalise,
                wedge position or delay axis, block delay, block correction,
                x range, save figure).
  2. HeNe     : panel opened with "HeNe correction...": intensity correction
                of the YVO4 blocks from HeNe scans (amplitude with blocks /
                amplitude without blocks). Needed only once in a while: the
                factors stay in the calibration bar and can be saved / loaded.
  3. Envelope : fringe amplitude of every ticked scan (cosine fit or energy of
                the spectral peak) -> envelope samples -> envelope fit.
  4. Spectrum : spectrum from the envelope samples, either with all the
                ticked scans (positive AND negative delays) or by symmetrising
                the positive delays (mirror image to negative delays).

The calibration (wavelength, zero delay, ps per mm of wedge, block
corrections) is in the bar at the top. Debug figures (zero delay, fringe
period, single-scan fits, HeNe fits) open in separate windows; tables are
printed in the console.

The analysis functions are copies of the ones of the original script (the
original cannot be imported: importing it would run all its cells).

Run:  python Analysis_enhanced_resolution_app.py
"""
import os
import pickle
import re
import traceback
import matplotlib
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.optimize import curve_fit

C_NM_PS = 299792.458                                  # speed of light [nm / ps]
DATA_DIR = r"C:\Users\marti\Desktop\Lab_temp\CUNY\YVO"   # folder where the file dialogs open
BLOCKS_MM = (6, 13, 19)                               # the three YVO4 blocks


# =============================================================================
# Files and labels
# =============================================================================
def read_csv_lia(path):
    """Lock-in scan saved by the acquisition: columns position_mm and r."""
    data = pd.read_csv(path)
    return np.asarray(data["position_mm"], float), np.asarray(data["r"], float)


def label_from_filename(path):
    """Trace label in the convention of the original script, from the file name:
        "20261124_165811.green_002nm_V_6_13_19mm.csv" -> "6+13+19 mm"
        "20261116_095659.HeNe_6mm_r2.csv"              -> "6 mm (3)"   (_r2 or _3 = repeat)
        "...HeNe_none_r1.csv"                          -> "none"
        "..._neg..."                                   -> "... _neg"   (blocks in the other arm)
    Anything else keeps the file name. Labels can be renamed in the app
    (e.g. to add "_neg" to the H scans)."""
    name = os.path.splitext(os.path.basename(path))[0]
    if "." in name:                                   # drop the time stamp "20261124_165811."
        name = name.split(".", 1)[1]
    low = name.lower()
    neg = "neg" in low
    repeat = re.search(r"_(r2|3)$", low.replace("_neg", "")) is not None   # second pass of the wedge
    m = re.search(r"(\d+(?:_\d+)*)\s*mm", low)        # block thicknesses before "mm" ("nm" is not matched)
    if m:
        base = "+".join(str(int(t)) for t in m.group(1).split("_")) + " mm"
    elif "none" in low:
        base = "none"
    else:
        return name
    return base + (" (3)" if repeat else "") + ("_neg" if neg else "")


def block_list(label):
    """Blocks named in a label: "6+13+19 mm (3)" -> [6, 13, 19], "none" -> []."""
    m = re.search(r"(\d+(?:\s*[+_]\s*\d+)*)\s*mm", label)
    return [] if not m else [int(float(t)) for t in re.split(r"[+_]", m.group(1))]


def is_negative(label):
    """True for the "_neg" scans: blocks in the other arm -> negative delay."""
    return re.search(r"neg", label, re.IGNORECASE) is not None


# =============================================================================
# Delays and corrections
# =============================================================================
def sellmeier_yvo4(lam_um):
    """Ordinary and extraordinary refractive index of YVO4 at lam_um [um]."""
    lam = np.asarray(lam_um, float)
    A1, B1, C1, D1 = 3.77834, 0.069736, 0.04724, -0.0108133
    A2, B2, C2, D2 = 4.59905, 0.110534, 0.04813, -0.0122676
    n_o = np.sqrt(A1 + B1 / (lam**2 - C1) + D1 * lam)
    n_e = np.sqrt(A2 + B2 / (lam**2 - C2) + D2 * lam)
    return n_o, n_e


def crystal_delay(d_mm, lam_um):
    """Phase delay [ps] between the two polarisations after d_mm of YVO4
    (optical axis in the plate plane, normal incidence): d (n_e - n_o) / c."""
    n_o, n_e = sellmeier_yvo4(lam_um)
    return float(d_mm) * 1e3 * (n_e - n_o) / 299.792458      # um / (um / ps)


def block_delay_ps(label, lam_um):
    """Delay [ps] of the blocks named in the label (total thickness), negative
    for the "_neg" scans (same blocks, other arm)."""
    d_mm = sum(block_list(label))
    if d_mm == 0:
        return 0.0
    return (-1.0 if is_negative(label) else 1.0) * crystal_delay(d_mm, lam_um)


def block_correction(label, corr):
    """Intensity correction of the blocks of a label: product of the factors of
    every block ("6+19 mm" -> corr[6] * corr[19], "none" -> 1). The "_neg"
    scans use the same factors as the positive ones."""
    factor = 1.0
    for b in block_list(label):
        factor *= corr.get(b, 1.0)
    return factor


def correct_oscillation(y, factor):
    """Divide only the oscillating part by factor, the mean is kept:
    y_corr = (y - <y>) / factor + <y>."""
    y = np.asarray(y, float)
    m = np.nanmean(y)
    return (y - m) / factor + m


# =============================================================================
# Fourier transform, fringe period, zero delay
# =============================================================================
def FourierDir(t, s, nu):
    """Direct Fourier transform on the frequencies nu, weight = gap to the next sample."""
    t = np.asarray(t, float).ravel()
    s = np.asarray(s, float).ravel()
    nu = np.asarray(nu, float).ravel()
    Dt = np.append(np.diff(t), np.diff(t)[-1])
    return (Dt * s) @ np.exp(-1j * 2 * np.pi * np.outer(t, nu))


def fringe_period(pos, interf, plot=False, label=""):
    """Fringe frequency [cycles / mm of wedge] and amplitude of a scan with a
    long-coherence source (HeNe or the laser), as fringe_cycles of the script:
      a) |DFT| of the mean-removed, Hamming-windowed trace on 10..200 cycles/mm,
         parabolic refinement of the peak (on the log);
      b) cosine fit A cos(2 pi f x + phi) + c0 seeded by it, 4 starting phases.
    Returns dict(A_fit, baseline, f, period_um, fig) (fig = None without plot)."""
    x = np.asarray(pos, float)
    y = np.asarray(interf, float)
    baseline = float(np.nanmean(y))
    s = y - baseline                                  # oscillating part
    yw = s * np.hamming(len(s))                       # no centre burst: symmetric window
    freqs = np.linspace(10.0, 200.0, 4000)            # cycles / mm
    spec = np.abs(FourierDir(x, yw, freqs))
    k = int(np.argmax(spec))
    k_ref = float(k)
    if 1 <= k < len(spec) - 1:                        # parabola through the 3 points around the maximum
        a, b, c = np.log(spec[k - 1:k + 2] + 1e-30)
        k_ref = k + 0.5 * (a - c) / (a - 2 * b + c)
    f_fft = freqs[0] + k_ref * (freqs[1] - freqs[0])

    def model(t, A, f, phi, c0):
        return A * np.cos(2 * np.pi * f * t + phi) + c0
    best = None
    for phi0 in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
        try:
            p, _ = curve_fit(model, x - x[0], s, p0=(np.sqrt(2) * np.std(s), f_fft, phi0, 0.0),
                             maxfev=20000)
        except RuntimeError:
            continue
        rms = np.sqrt(np.mean((model(x - x[0], *p) - s) ** 2))
        if best is None or rms < best[1]:
            best = (p, rms)
    f_fit = abs(best[0][1]) if best is not None else np.nan
    A_fit = abs(best[0][0]) if best is not None else np.nan
    f_best = f_fit if np.isfinite(f_fit) else f_fft
    out = dict(A_fit=A_fit, baseline=baseline, f=f_best, f_fft=f_fft,
               period_um=1e3 / f_best, fig=None)
    print(f"fringe period [{label}]: FFT {f_fft:.3f}, fit {f_fit:.3f} cycles/mm -> "
          f"{out['period_um']:.4f} um, A = {A_fit:.4e}, baseline = {baseline:.4e}")
    if plot:
        fig = Figure(figsize=(12, 4.5))
        a1, a2 = fig.subplots(1, 2)
        a1.plot(x, y, ".-", ms=3, lw=0.8, label="measured")
        if best is not None:
            a1.plot(x, model(x - x[0], *best[0]) + baseline, "r-", lw=0.8, alpha=0.7, label="cosine fit")
        a1.set_xlim(x[0], x[0] + 12 * out["period_um"] * 1e-3)   # first 12 fringes
        a1.set_xlabel("wedge position [mm]"); a1.set_ylabel("lock-in R")
        a1.set_title(f"{label}: first 12 fringes"); a1.legend(fontsize=8); a1.grid(alpha=0.3)
        a2.plot(freqs, spec / spec.max())
        a2.axvline(f_best, color="r", ls="--", lw=0.8)
        a2.set_xlabel("cycles / mm"); a2.set_ylabel("|DFT| (norm.)")
        a2.set_title(f"{f_best:.3f} cycles/mm, period {out['period_um']:.4f} um"); a2.grid(alpha=0.3)
        fig.tight_layout()
        out["fig"] = fig
    return out


def zero_delay(pos, interf, zero_hyp=None):
    """Zero delay [mm] of a broad-source scan with its centre burst, from the
    slope of the spectral phase (as zero_delay of the script):
      phase of FourierDir(pos - zero_hyp, ...) = slope * nu + phi0,
      zero = zero_hyp - slope / (2 pi), magnitude used as weight.
    zero_hyp must be within a few mm of the burst (None -> position of the
    largest excursion from the mean). Returns (zero, fig)."""
    pos = np.asarray(pos, float)
    interf = np.asarray(interf, float)
    s = interf - np.mean(interf)
    if zero_hyp is None:
        zero_hyp = float(pos[np.argmax(np.abs(s))])
    pseudofr = np.linspace(100.0, 200.0, 2000)       # mm^-1
    spec = FourierDir(pos - zero_hyp, s, pseudofr)
    mag = np.abs(spec)
    imax = int(np.argmax(mag))
    ok = mag > 0.2 * mag[imax]                        # contiguous band above 20 % of the peak
    lo = imax
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = imax
    while hi < len(ok) - 1 and ok[hi + 1]:
        hi += 1
    nu_b = pseudofr[lo:hi + 1]
    ph_b = np.unwrap(np.angle(spec[lo:hi + 1]))
    slope, phi0 = np.polyfit(nu_b, ph_b, 1, w=mag[lo:hi + 1])
    zero = zero_hyp - slope / (2 * np.pi)
    print(f"zero delay: band {nu_b[0]:.1f}-{nu_b[-1]:.1f} mm^-1, zero_hyp {zero_hyp:.4f} mm "
          f"-> zero {zero:.6f} mm, residual phase {(phi0 + np.pi) % (2 * np.pi) - np.pi:+.3f} rad")
    fig = Figure(figsize=(15, 4.5))
    a1, a2, a3 = fig.subplots(1, 3)
    a1.plot(pos, s, lw=0.8)
    a1.axvline(zero_hyp, color="r", ls=":", lw=1.5, label=f"zero_hyp {zero_hyp:.4f} mm")
    a1.axvline(zero, color="g", ls="--", lw=1.0, label=f"zero {zero:.4f} mm")
    a1.set_xlabel("wedge position [mm]"); a1.set_title("interferogram"); a1.legend(fontsize=8); a1.grid(alpha=0.3)
    a2.plot(pseudofr, mag)
    a2.axvspan(nu_b[0], nu_b[-1], color="C1", alpha=0.2, label="band of the fit")
    a2.set_xlabel("pseudofrequency [mm$^{-1}$]"); a2.set_title("|spectrum|"); a2.legend(fontsize=8); a2.grid(alpha=0.3)
    a3.plot(nu_b, ph_b, label="spectral phase")
    a3.plot(nu_b, slope * nu_b + phi0, "r--", label="linear fit")
    a3.set_xlabel("pseudofrequency [mm$^{-1}$]"); a3.set_ylabel("phase [rad]")
    a3.set_title("spectral phase"); a3.legend(fontsize=8); a3.grid(alpha=0.3)
    fig.tight_layout()
    return zero, fig


# =============================================================================
# Amplitude of one scan (copies of fit_fringe_scan and amplitude_fringe_scan)
# =============================================================================
def _search_spectrum(tau, s, f0_thz, search_bins, oversample):
    """Steps a) and b) shared by the two methods: |DFT| of the windowed scan on
    f0 +/- search_bins / T (step 1 / (oversample T)) and parabolic refinement
    of its maximum (least-squares parabola through 7 points)."""
    T = tau[-1] - tau[0]
    df = 1.0 / (oversample * abs(T))
    freqs = f0_thz + np.arange(-search_bins * oversample, search_bins * oversample + 1) * df
    dt = np.append(np.diff(tau), np.diff(tau)[-1])
    spec = np.abs((dt * s * np.hamming(len(s))) @ np.exp(-1j * 2 * np.pi * np.outer(tau, freqs)))
    k = int(np.argmax(spec))
    f_seed = freqs[k]
    half = 3
    if half <= k <= len(spec) - 1 - half:
        u = (freqs[k - half:k + half + 1] - freqs[k]) / df
        p2, p1, _ = np.polyfit(u, spec[k - half:k + half + 1], 2)
        if p2 < 0 and abs(-p1 / (2 * p2)) <= half:
            f_seed = freqs[k] - p1 / (2 * p2) * df
    return freqs, spec, k, f_seed, dt


def fit_fringe_scan(tau_ps, y, f0_thz, search_bins=5.0, oversample=40):
    """Cosine fit A cos(2 pi f t + phi) + c0 of one scan on its delay axis,
    seeded by the search spectrum. Returns amp, mean, f_thz, lambda_nm, phi,
    rms, 1-sigma errors (amp_err, f_thz_err, lambda_nm_err, vis_err), r2,
    freqs, spec, f_seed, fit (fitted curve or None)."""
    tau = np.asarray(tau_ps, float)
    y = np.asarray(y, float)
    mean = float(np.mean(y))
    s = y - mean
    freqs, spec, _, f_seed, _ = _search_spectrum(tau, s, f0_thz, search_bins, oversample)
    t = tau - tau[0]

    def model(t, A, f, phi, c0):
        return A * np.cos(2.0 * np.pi * f * t + phi) + c0
    best = None
    for phi0 in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
        try:
            p, pcov = curve_fit(model, t, s, p0=(np.sqrt(2) * np.std(s), f_seed, phi0, 0.0), maxfev=20000)
        except RuntimeError:
            continue
        rms = float(np.sqrt(np.mean((model(t, *p) - s) ** 2)))
        if best is None or rms < best[1]:
            best = (p, rms, pcov)
    nan = np.nan
    if best is None:                                  # fit failed: DFT seed only
        return dict(amp=nan, mean=mean, f_thz=f_seed, lambda_nm=C_NM_PS / f_seed, phi=nan, rms=nan,
                    amp_err=nan, f_thz_err=nan, lambda_nm_err=nan, vis_err=nan, r2=nan,
                    freqs=freqs, spec=spec, f_seed=f_seed, fit=None)
    (A, f, phi, c0), rms, pcov = best
    if A < 0:                                         # unique form: A > 0, f > 0, phi in (-pi, pi]
        A, phi = -A, phi + np.pi
    if f < 0:
        f, phi = -f, -phi
    phi = (phi + np.pi) % (2 * np.pi) - np.pi
    err = np.sqrt(np.abs(np.diag(pcov))) if np.all(np.isfinite(pcov)) else np.full(4, nan)
    ss_res = float(np.sum((model(t, *best[0]) - s) ** 2))
    ss_tot = float(np.sum(s ** 2))
    return dict(amp=A, mean=mean + c0, f_thz=f, lambda_nm=C_NM_PS / f, phi=phi, rms=rms,
                amp_err=float(err[0]), f_thz_err=float(err[1]),
                lambda_nm_err=C_NM_PS / f ** 2 * float(err[1]), vis_err=float(err[0]) / (mean + c0),
                r2=1.0 - ss_res / ss_tot if ss_tot > 0 else nan,
                freqs=freqs, spec=spec, f_seed=f_seed, fit=model(t, *best[0]) + mean)


def amplitude_fringe_scan(tau_ps, y, f0_thz, search_bins=5.0, oversample=40):
    """Amplitude of one scan from the ENERGY of its spectral peak (Parseval):
    integral |S|^2 dnu = (A^2 / 4) sum(w^2 |dt|) -> A = 2 sqrt(E / sum(w^2 |dt|)).
    Independent of the peak shape. amp_area = 2 x area of |S|, for comparison."""
    tau = np.asarray(tau_ps, float)
    y = np.asarray(y, float)
    mean = float(np.mean(y))
    s = y - mean
    freqs, spec, k, f_seed, dt = _search_spectrum(tau, s, f0_thz, search_bins, oversample)
    w = np.hamming(len(s))
    thr = 0.01                                        # band: contiguous, down to 1 % of the peak
    lo = k
    while lo > 0 and spec[lo - 1] > thr * spec[k]:
        lo -= 1
    hi = k
    while hi < len(spec) - 1 and spec[hi + 1] > thr * spec[k]:
        hi += 1
    energy = np.trapezoid(spec[lo:hi + 1] ** 2, freqs[lo:hi + 1])
    A = 2.0 * np.sqrt(energy / np.sum(w ** 2 * np.abs(dt)))     # |dt|: the _neg scans run backwards
    A_area = 2.0 * np.trapezoid(spec[lo:hi + 1], freqs[lo:hi + 1])
    return dict(amp=A, amp_area=A_area, mean=mean, f_thz=f_seed, lambda_nm=C_NM_PS / f_seed,
                freqs=freqs, spec=spec, f_seed=f_seed)


def envelope_samples(traces, zero_mm, ps_per_mm, lam_um, f0_thz, fit=True, corr=None):
    """One envelope sample per scan, as envelope_samples of the script:
        tau [ps] = (pos - zero_mm) * ps_per_mm + block_delay_ps(label)
    corr : {6: f6, 13: f13, 19: f19} -> the oscillation of each scan is first
           divided by the correction of its blocks; None -> no correction.
    fit  : True -> cosine fit, False -> energy of the spectral peak.
    Returns the rows sorted by central delay."""
    nan = np.nan
    rows = []
    for label, (pos, y) in traces.items():
        x = np.asarray(pos, float)
        y = np.asarray(y, float)
        c = block_correction(label, corr) if corr else 1.0
        if c != 1.0:
            y = correct_oscillation(y, c)             # only the modulation, mean kept
        b = block_delay_ps(label, lam_um)
        tau = (x - zero_mm) * ps_per_mm + b
        if fit:
            r = fit_fringe_scan(tau, y, f0_thz)
            method = "cosine fit"
        else:
            r = amplitude_fringe_scan(tau, y, f0_thz)
            r.update(phi=nan, rms=nan, amp_err=nan, vis_err=nan, f_thz_err=nan,
                     lambda_nm_err=nan, r2=nan, fit=None)
            method = "spectral energy"
        rows.append(dict(label=label, tau_ps=float(tau.mean()), block_ps=b, corr=c, method=method,
                         amp=r["amp"], amp_area=r.get("amp_area", nan), mean=r["mean"],
                         vis=r["amp"] / r["mean"], f_thz=r["f_thz"], lambda_nm=r["lambda_nm"],
                         phi=r["phi"], rms=r["rms"], amp_err=r["amp_err"], vis_err=r["vis_err"],
                         f_thz_err=r["f_thz_err"], lambda_nm_err=r["lambda_nm_err"], r2=r["r2"],
                         tau=tau, y=y, fit=r["fit"], freqs=r["freqs"], spec=r["spec"],
                         f_seed=r["f_seed"]))
    rows.sort(key=lambda d: d["tau_ps"])
    print(f"amplitude from: {'cosine fit' if fit else 'spectral energy (Parseval)'}")
    print("  scan                 delay [ps]  block [ps]   corr    amp        mean       vis     f [THz]    R^2")
    for d in rows:
        print(f"  {d['label']:<18s} {d['tau_ps']:9.3f}  {d['block_ps']:9.3f}  {d['corr']:6.4f}  "
              f"{d['amp']:9.3e}  {d['mean']:9.3e}  {d['vis']:6.4f}  {d['f_thz']:9.4f}  {d['r2']:6.4f}")
    return rows


def plot_fringe_fit(d):
    """Debug figure of ONE scan: points + fitted cosine, parameters, search spectrum."""
    tau, y = d["tau"], d["y"]
    fig = Figure(figsize=(13, 4.2))
    a_scan, a_text, a_spec = fig.subplots(1, 3, gridspec_kw=dict(width_ratios=[3.2, 1.7, 2.8]))
    a_text.axis("off")
    a_scan.plot(tau, y, "-o", ms=3, lw=0.7, color="C0", alpha=0.8, label="measured")
    if d["fit"] is not None:
        t_fine = np.linspace(tau[0], tau[-1], max(20 * len(tau), 400))
        a_scan.plot(t_fine, d["amp"] * np.cos(2 * np.pi * d["f_thz"] * (t_fine - tau[0]) + d["phi"]) + d["mean"],
                    "-", color="C3", lw=1.2, label="fit")
        params = (f"A    = {d['amp']:.3e} ± {d['amp_err']:.1e}\nmean = {d['mean']:.3e}\n"
                  f"vis  = {d['vis']:.4f} ± {d['vis_err']:.1e}\nf    = {d['f_thz']:.4f} THz\n"
                  f"λ    = {d['lambda_nm']:.3f} nm\nφ    = {d['phi']:+.2f} rad\n"
                  f"rms  = {d['rms']:.2e}\nR²   = {d['r2']:.4f}\n"
                  f"block = {d['block_ps']:.3f} ps\ncorr = {d['corr']:.4f}")
    elif d["method"] == "spectral energy":
        params = (f"amplitude from the\nspectral peak energy\n\nA    = {d['amp']:.3e}\n"
                  f"A (area) = {d['amp_area']:.3e}\nmean = {d['mean']:.3e}\nvis  = {d['vis']:.4f}\n"
                  f"f    = {d['f_thz']:.4f} THz\nλ    = {d['lambda_nm']:.3f} nm\n"
                  f"block = {d['block_ps']:.3f} ps\ncorr = {d['corr']:.4f}")
    else:
        params = "fit FAILED\n(seed only)"
    a_text.text(0.0, 0.5, params, transform=a_text.transAxes, va="center", ha="left", fontsize=8,
                family="monospace", bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    a_scan.set_title(f"{d['label']}   (central delay {d['tau_ps']:.3f} ps)", fontsize=10)
    a_scan.set_xlabel("delay [ps]"); a_scan.set_ylabel("lock-in R")
    a_scan.xaxis.set_major_locator(MaxNLocator(5))
    a_scan.legend(fontsize=8, loc="upper right"); a_scan.grid(alpha=0.3)
    a_spec.plot(d["freqs"], d["spec"] / d["spec"].max(), "-", color="C0", lw=1.0)
    a_spec.axvline(d["f_seed"], color="0.4", ls="--", lw=1.0, label=f"seed {d['f_seed']:.4f} THz")
    if d["fit"] is not None:
        a_spec.axvline(d["f_thz"], color="C3", lw=1.0, label=f"fit {d['f_thz']:.4f} THz")
    a_spec.set_xlim(d["freqs"][0], d["freqs"][-1])
    a_spec.set_xlabel("frequency [THz]"); a_spec.set_ylabel("|DFT| (norm.)")
    a_spec.set_title("search spectrum", fontsize=10); a_spec.legend(fontsize=8); a_spec.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# =============================================================================
# Reference spectrum and envelope models
# =============================================================================
def _fwhm_crossings(x, y):
    """FWHM of y(x) from the outermost half-maximum crossings (linear interpolation)."""
    h = 0.5 * np.max(y)
    above = np.where(y >= h)[0]
    if len(above) == 0:
        return np.nan
    i0, i1 = above[0], above[-1]
    xl = x[i0] if i0 == 0 else np.interp(h, [y[i0 - 1], y[i0]], [x[i0 - 1], x[i0]])
    xr = x[i1] if i1 == len(x) - 1 else np.interp(h, [y[i1 + 1], y[i1]], [x[i1 + 1], x[i1]])
    return float(abs(xr - xl))


def spectrum_from_file(path):
    """Two-column text file (wavelength [nm], counts) -> dict(wvl_nm, S_wl,
    nu_thz, S_nu, fwhm_nm, fwhm_thz), sorted, S_nu = S_wl wvl^2 / c."""
    data = np.loadtxt(path)
    wvl, S = data[:, 0], data[:, 1]
    keep = np.isfinite(wvl) & (wvl > 0)
    o = np.argsort(wvl[keep])
    wvl, S_wl = wvl[keep][o], S[keep][o]
    nu = C_NM_PS / wvl
    S_nu = S_wl * wvl ** 2 / C_NM_PS
    o = np.argsort(nu)
    nu, S_nu = nu[o], S_nu[o]
    out = dict(wvl_nm=wvl, S_wl=S_wl, nu_thz=nu, S_nu=S_nu, path=path,
               fwhm_nm=_fwhm_crossings(wvl, S_wl), fwhm_thz=_fwhm_crossings(nu, S_nu))
    print(f"reference spectrum {path}: {len(wvl)} points, FWHM {out['fwhm_nm'] * 1e3:.1f} pm "
          f"= {out['fwhm_thz'] * 1e3:.2f} GHz")
    return out


def env_gauss(tau, a, tc):
    """Gaussian line -> a exp(-(tau / tc)^2)."""
    return a * np.exp(-(tau / tc) ** 2)


def env_lorentz(tau, a, tc):
    """Lorentzian line -> a exp(-|tau| / tc)."""
    return a * np.exp(-np.abs(tau) / tc)


def env_sinc(tau, a, tc):
    """Rectangular line of width 1/tc -> a |sinc(tau / tc)|, first zero at tc."""
    return a * np.abs(np.sinc(tau / tc))


def env_sinc2(tau, a, tc):
    """Triangular line -> a sinc(tau / tc)^2, first zero at tc."""
    return a * np.sinc(tau / tc) ** 2


def env_real(spec):
    """Envelope of the MEASURED reference spectrum, stretched in delay:
    env(tau, a, s) = a |gamma_meas(|tau| / s)|; s > 1 -> true line narrower
    than the reference by s. Carries .fwhm_thz for the linewidth."""
    nu, S = spec["nu_thz"], spec["S_nu"]
    dnu = np.gradient(nu)
    w = dnu * S / np.sum(dnu * S)                     # gamma(0) = 1

    def model(tau, a, s):
        t = np.abs(np.atleast_1d(np.asarray(tau, float))) / s
        return a * np.abs(w @ np.exp(-2j * np.pi * np.outer(nu, t)))
    model.fwhm_thz = spec["fwhm_thz"]
    return model


BASE_MODELS = {"gaussian": env_gauss, "lorentzian": env_lorentz,
               "rectangle": env_sinc, "triangle": env_sinc2}


def linewidth_ghz(name, tc_ps, models):
    """FWHM [GHz] of the line from the characteristic time of its envelope."""
    if name == "gaussian":
        return 2.0 * np.sqrt(np.log(2.0)) / (np.pi * tc_ps) * 1e3
    if name in ("rectangle", "triangle"):
        return 1.0 / tc_ps * 1e3
    if name == "real":
        return models["real"].fwhm_thz / tc_ps * 1e3  # tc_ps is the stretch s here
    return 1.0 / (np.pi * tc_ps) * 1e3                 # lorentzian


def fit_envelope(rows, model, fit_centre, quantity, models):
    """Fit the envelope samples (quantity = 'vis' or 'amp' vs central delay)
    with one model or with all ('auto', best rms). Returns dict(model, a,
    tc_ps, tc_err_ps, t0_ps, fwhm_ghz, fwhm_err_ghz, fwhm_pm, f0_thz, rms,
    func, params)."""
    t = np.array([d["tau_ps"] for d in rows])
    v = np.array([d[quantity] for d in rows])
    names = list(models) if model == "auto" else [model]
    tc0 = max(np.max(np.abs(t)), 1.0)                 # seed: decay over the sampled range
    a_hi = 10.0 * np.nanmax(v)                        # amplitude bound (works for vis and amp)
    best = None
    for name in names:
        base = models[name]
        p0, lo, hi = ((v.max(), 1.0), (0, 0.2), (a_hi, 5.0)) if name == "real" else \
                     ((v.max(), tc0), (0, 1e-3), (a_hi, 1e6))
        f = base
        if fit_centre:                                # also the delay of the maximum
            f = lambda tau, a, tc, t0, base=base: base(tau - t0, a, tc)
            p0, lo, hi = p0 + (0.0,), lo + (-1e6,), hi + (1e6,)
        try:
            p, cov = curve_fit(f, t, v, p0=p0, bounds=(lo, hi), maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        rms = float(np.sqrt(np.mean((f(t, *p) - v) ** 2)))
        if best is None or rms < best["rms"]:
            err = float(np.sqrt(cov[1, 1])) if np.isfinite(cov[1, 1]) else np.nan
            fw = linewidth_ghz(name, p[1], models)
            best = dict(model=name, a=float(p[0]), tc_ps=float(p[1]), tc_err_ps=err,
                        t0_ps=float(p[2]) if fit_centre else 0.0, fwhm_ghz=fw,
                        fwhm_err_ghz=fw * err / p[1], rms=rms, func=f, params=p)
    if best is None:
        raise RuntimeError("envelope fit failed")
    f0 = float(np.nanmean([d["f_thz"] for d in rows]))
    best["f0_thz"] = f0
    best["fwhm_pm"] = C_NM_PS * best["fwhm_ghz"] * 1e-3 / f0 ** 2 * 1e3
    print(f"envelope fit ({best['model']}): a = {best['a']:.4f}, tc = {best['tc_ps']:.3f} "
          f"+/- {best['tc_err_ps']:.3f}, FWHM {best['fwhm_ghz']:.2f} GHz = {best['fwhm_pm']:.2f} pm, "
          f"rms {best['rms']:.4f}")
    return best


# =============================================================================
# Spectrum from the envelope samples
# =============================================================================
def delay_set(tau, g, mode):
    """Delays and envelope values that go into the transform.
    mode 'all'        : the ticked scans as they are (positive and negative delays);
    mode 'symmetrise' : only the positive delays, copied to negative delays;
                        the scan closest to zero is kept once (not mirrored).
    Returns (tau, g) sorted by delay."""
    tau = np.asarray(tau, float)
    g = np.asarray(g, float)
    if mode == "symmetrise":
        i0 = int(np.argmin(np.abs(tau)))              # the zero-delay scan ("none")
        keep = (tau > 0) & (np.arange(tau.size) != i0)
        t, v = tau[keep], g[keep]
        tau = np.concatenate([-t, [tau[i0]], t])
        g = np.concatenate([v, [g[i0]], v])
    o = np.argsort(tau)
    return tau[o], g[o]


def sign_lobes(tau, g, thr):
    """Signed envelope: on each side of zero delay, walking outwards, the sign
    flips every time the samples enter a dip below thr x peak (a zero of the
    degree of coherence). Samples inside a dip take the sign of the next lobe."""
    g_signed = np.array(g, float)
    peak = np.max(g)
    for side in (tau >= 0, tau < 0):
        idx = np.where(side)[0]
        idx = idx[np.argsort(np.abs(tau[idx]))]       # from zero delay outwards
        sign, in_dip = 1.0, False
        for k in idx:
            below = g[k] < thr * peak
            if below and not in_dip:
                sign = -sign
            in_dip = below
            g_signed[k] = sign * g[k]
    return g_signed


def apodisation(tau, kind, tau_max):
    """Window vs delay: 1 at zero delay, tapering to the last sample at +/- tau_max."""
    u = np.abs(tau) / tau_max
    if kind == "hamming":
        return 0.54 + 0.46 * np.cos(np.pi * u)
    if kind == "hann":
        return 0.5 * (1 + np.cos(np.pi * u))
    if kind == "triangle":
        return 1.0 - u
    if kind == "gaussian":
        return np.exp(-0.5 * (2.0 * u) ** 2)
    return np.ones_like(u)


def transform_envelope(tau, g, dnu, uniform):
    """Spectrum around the carrier from the signed envelope (real part, peak 1):
    uniform grid -> FourierDir (equal steps); measured delays -> weights =
    half gap on each side of every sample (np.gradient)."""
    if uniform:
        S = FourierDir(tau, g, dnu).real
    else:
        S = ((np.gradient(tau) * g) @ np.exp(-1j * 2 * np.pi * np.outer(tau, dnu))).real
    return S / S.max()


# =============================================================================
# GUI helpers
# =============================================================================
def save_figure(fig, path):
    """Pickle the whole figure: a re-editable file, the equivalent of a MATLAB
    .fig. Reopen it with open_figure() below."""
    with open(path, "wb") as f:
        pickle.dump(fig, f)


def open_figure(path=None):
    r"""Reopen a figure saved with save_figure() in an ordinary matplotlib window
    and return it, so anything in it can be changed from the console:

        from Analysis_enhanced_resolution_app import open_figure
        fig = open_figure()                      # or open_figure(r"C:\...\traces.pkl")
        ax = fig.axes[0]
        ax.get_legend().remove()                 # drop the legend
        ax.set_xlabel("delay [ps]"); ax.set_xlim(0, 5)
        ax.lines[0].set_color("k"); ax.lines[0].set_linewidth(1.5)
        fig.canvas.draw()                        # redraw after the changes
        fig.savefig("figure.png", dpi=300)

    The app builds its figures with Figure(), not with pyplot, so a reopened one
    has no window of its own: the pyplot manager below is what gives it one. With
    the Qt backend (Spyder's default) that window also carries the toolbar's
    "Edit axis, curve and image parameters" dialog, which is as close to the
    MATLAB property editor as matplotlib gets.

    A figure pickle only DRAWS in the matplotlib that wrote it, so a file saved
    elsewhere is returned without a window instead of failing inside draw()."""
    import warnings
    import matplotlib.pyplot as plt
    if path is None:
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(title="Select a saved figure",
                                          filetypes=[("Python figure", "*.pkl")])
        root.destroy()
    if not path:
        return None
    with warnings.catch_warnings(record=True) as caught:   # matplotlib warns here
        warnings.simplefilter("always")                    # if the version changed
        with open(path, "rb") as f:
            fig = pickle.load(f)
    stale = [str(c.message) for c in caught
             if "saved with matplotlib version" in str(c.message)]
    if stale:
        # The axes come back without attributes the newer matplotlib expects
        # (_axis_map, then _converter, ...) and the failure surfaces much later,
        # inside draw(), as an opaque AttributeError. The curves themselves do
        # survive the load, so hand the figure back unshown and say what can
        # still be done with it.
        print("WARNING: " + stale[0])
        print(f"  This is matplotlib {matplotlib.__version__}: drawing that figure here")
        print("  would fail, so it is returned WITHOUT a window. Either reopen it from")
        print("  the environment that saved it, or carry it over to this one:")
        print("      fig = replot_figure(fig)             # the same curves, drawable here")
        print("      export_axes_data(fig, 'figure.csv')  # or only the data behind them")
        return fig
    manager = plt.figure(figsize=fig.get_size_inches()).canvas.manager
    manager.canvas.figure = fig                   # hand that window to the figure
    fig.set_canvas(manager.canvas)
    plt.show()
    return fig


def _stale_get(fn, default=None):
    """Read one property of a figure pickled by another matplotlib: anything
    that reaches into its axis machinery raises, and a failure here only means
    that property is lost."""
    try:
        return fn()
    except Exception:                             # noqa: BLE001
        return default


def replot_figure(fig, show=True):
    """A NEW figure, in the matplotlib running now, carrying the curves of
    `fig`. For a figure open_figure() could not show because another version
    saved it: the curves and their styling survive the load, only the drawing
    machinery does not, so they are simply drawn again here.

        fig = open_figure(r"C:/.../traces.pkl")    # warns: saved by 3.9.2
        fig = replot_figure(fig)                   # redrawn here, editable
        fig.axes[0].get_legend().remove()
        fig.canvas.draw()

    Lines only: images, bars and shaded bands are not rebuilt."""
    import matplotlib.pyplot as plt
    new = Figure(figsize=_stale_get(fig.get_size_inches, (8, 5.5)),
                 dpi=_stale_get(fig.get_dpi, 100))
    for ax in fig.axes:
        a = new.add_axes(_stale_get(ax.get_position, (0.1, 0.1, 0.85, 0.85)))
        for ln in _stale_get(ax.get_lines, []):
            a.plot(ln.get_xdata(), ln.get_ydata(), label=ln.get_label(),
                   color=ln.get_color(), linestyle=ln.get_linestyle(),
                   linewidth=ln.get_linewidth(), marker=ln.get_marker(),
                   markersize=ln.get_markersize(), alpha=ln.get_alpha())
        a.set_xlabel(_stale_get(ax.get_xlabel, ""))
        a.set_ylabel(_stale_get(ax.get_ylabel, ""))
        a.set_title(_stale_get(ax.get_title, ""))
        for setter, getter in ((a.set_xlim, ax.get_xlim), (a.set_ylim, ax.get_ylim),
                               (a.set_xscale, ax.get_xscale), (a.set_yscale, ax.get_yscale)):
            v = _stale_get(getter)
            if v is not None:
                _stale_get(lambda: setter(v))
        if _stale_get(lambda: ax.xaxis._major_tick_kw.get("gridOn"), False):
            a.grid(alpha=0.3)
        old = _stale_get(ax.get_legend)
        if old is not None:
            a.legend(fontsize=_stale_get(lambda: old.get_texts()[0].get_fontsize()),
                     ncol=_stale_get(lambda: old._ncols, 1),
                     loc=_stale_get(lambda: old._loc, 0))
    if show:
        manager = plt.figure(figsize=new.get_size_inches()).canvas.manager
        manager.canvas.figure = new               # hand that window to the rebuild
        new.set_canvas(manager.canvas)
        plt.show()
    return new


def export_axes_data(fig, path):
    """Every curve of the figure as a pair of columns in one csv, so it can be
    replotted anywhere. Line plots only: images, bars and shaded bands are not
    exported. Returns the number of curves written."""
    cols, many = {}, len(fig.axes) > 1
    for i, ax in enumerate(fig.axes):
        for j, line in enumerate(ax.get_lines()):
            lab = line.get_label()
            if lab.startswith("_"):               # matplotlib's "no label"
                lab = f"line{j}"
            base = f"ax{i}_{lab}" if many else lab
            name, k = base, 1
            while f"{name}_x" in cols:            # the same label twice in one axes
                name, k = f"{base}_{k}", k + 1
            cols[f"{name}_x"] = pd.Series(line.get_xdata())
            cols[f"{name}_y"] = pd.Series(line.get_ydata())
    if not cols:
        raise RuntimeError("there are no line plots in this figure")
    pd.DataFrame(cols).to_csv(path, index=False)
    return len(cols) // 2


def export_bar(parent, fig, name="figure"):
    """The row under every figure: save the figure object itself (re-editable)
    or the data behind it. The png button is the matplotlib toolbar's own."""
    bar = ttk.Frame(parent)
    bar.pack(side=tk.BOTTOM, fill=tk.X)

    def save_fig():
        p = filedialog.asksaveasfilename(parent=parent, title="Save the figure object",
                                         defaultextension=".pkl", initialfile=f"{name}.pkl",
                                         filetypes=[("Python figure", "*.pkl")])
        if p:
            save_figure(fig, p)
            print(f"figure saved to {p}\n  reopen and edit it with: "
                  f"open_figure(r\"{p}\")\n  (written by matplotlib "
                  f"{matplotlib.__version__}: it reopens only in that version)")

    def save_data():
        p = filedialog.asksaveasfilename(parent=parent, title="Export the plotted data",
                                         defaultextension=".csv", initialfile=f"{name}.csv",
                                         filetypes=[("CSV", "*.csv")])
        if not p:
            return
        try:
            n = export_axes_data(fig, p)
        except RuntimeError as e:
            messagebox.showwarning("Export", str(e), parent=parent)
            return
        print(f"{n} curves written to {p}")

    ttk.Button(bar, text="Save figure (.pkl)", command=save_fig).pack(side=tk.LEFT, padx=2, pady=2)
    ttk.Button(bar, text="Export data (.csv)", command=save_data).pack(side=tk.LEFT, padx=2)
    ttk.Label(bar, text="(.pkl reopens with open_figure() and can then be edited "
                        "like a MATLAB figure)").pack(side=tk.LEFT, padx=8)
    return bar


def figure_panel(parent, figsize=(8, 5.5), name="figure"):
    """Figure + canvas + toolbar packed in parent. Returns (fig, canvas)."""
    fig = Figure(figsize=figsize, dpi=100)
    canvas = FigureCanvasTkAgg(fig, master=parent)
    NavigationToolbar2Tk(canvas, parent).update()     # zoom / pan / save
    export_bar(parent, fig, name)                     # save the figure or its data
    canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    return fig, canvas


def entry(parent, text, value, width=8):
    """Label + entry packed side by side. Returns the entry."""
    ttk.Label(parent, text=text).pack(side=tk.LEFT, padx=(6, 2))
    e = ttk.Entry(parent, width=width)
    e.insert(0, value)
    e.pack(side=tk.LEFT)
    return e


# =============================================================================
# The app
# =============================================================================
class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Enhanced spectral resolution")
        # 85 % of the screen, so the side panels fit
        self.geometry(f"{int(self.winfo_screenwidth() * 0.85)}x{int(self.winfo_screenheight() * 0.85)}")
        self.minsize(1000, 600)
        self.traces = {}                              # label -> (pos_mm, interf)
        self.paths = {}                               # label -> file
        self.use = {}                                 # label -> ticked (used and shown)
        self.rows = []                                # envelope samples of the last computation
        self.env_fit = None                           # last envelope fit
        self.hene_traces, self.hene_paths = {}, {}    # traces of the HeNe panel
        self.hene_win = None
        self._real_cache = {}                         # reference file -> env_real model
        self._build_calibration()
        self.status = ttk.Label(self, text="Load the traces with 'Load CSV...'", anchor="w", relief="sunken")
        self.status.pack(side=tk.BOTTOM, fill=tk.X)   # packed before the notebook: always visible
        nb = ttk.Notebook(self)
        nb.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self._build_traces_tab(nb)
        self._build_envelope_tab(nb)
        self._build_spectrum_tab(nb)
        self.redraw_traces()

    # ---------------------------------------------------------------- utilities
    def say(self, text):
        """Status bar + console."""
        self.status.config(text=text)
        print(text)

    def safe(self, fn):
        """Wrap a button callback: errors go to a message box (and the
        traceback to the console) instead of killing the callback silently."""
        def wrapped(*args):
            self.config(cursor="watch"); self.update_idletasks()
            try:
                fn(*args)
            except Exception as e:                    # noqa: BLE001
                traceback.print_exc()
                messagebox.showerror("Error", str(e), parent=self)
            finally:
                self.config(cursor="")
        return wrapped

    def figure_window(self, fig, title):
        """Debug figure in its own window, with the matplotlib toolbar."""
        top = tk.Toplevel(self)
        top.title(title)
        canvas = FigureCanvasTkAgg(fig, master=top)
        NavigationToolbar2Tk(canvas, top).update()
        export_bar(top, fig, re.sub(r"[^\w.-]+", "_", title).strip("_") or "figure")
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        canvas.draw()

    @staticmethod
    def num(e, name):
        """Float from an entry, with a readable error."""
        try:
            return float(e.get())
        except ValueError:
            raise ValueError(f"'{name}' is not a number: {e.get()!r}") from None

    # calibration values (read every time, so an edit is picked up at once)
    def lam_nm(self):
        return self.num(self.e_lam, "λ [nm]")

    def lam_um(self):
        return self.lam_nm() * 1e-3

    def f0_thz(self):
        return C_NM_PS / self.lam_nm()                # carrier of the laser

    def zero_mm(self):
        return self.num(self.e_zero, "zero delay")

    def ps_per_mm(self):
        return self.num(self.e_psmm, "ps / mm")

    def corr(self):
        return {b: self.num(e, f"correction {b} mm") for b, e in self.e_corr.items()}

    # ---------------------------------------------------------------- calibration bar
    def _build_calibration(self):
        bar = ttk.LabelFrame(self, text="Calibration", padding=4)
        bar.pack(side=tk.TOP, fill=tk.X, padx=6, pady=(6, 0))
        self.e_lam = entry(bar, "λ [nm]", "532", 7)
        self.e_lam.bind("<Return>", lambda *_: (self.refresh_tree(), self.redraw_traces()))
        self.e_zero = entry(bar, "zero delay [mm]", "-5.15", 10)
        self.e_zero.bind("<Return>", lambda *_: self.redraw_traces())
        ttk.Button(bar, text="from ZPD scan...", command=self.safe(self.zero_from_zpd)).pack(side=tk.LEFT, padx=2)
        self.e_psmm = entry(bar, "ps / mm", "0.26945", 9)
        self.e_psmm.bind("<Return>", lambda *_: self.redraw_traces())
        ttk.Button(bar, text="from selected trace", command=self.safe(self.psmm_from_trace)).pack(side=tk.LEFT, padx=2)
        ttk.Separator(bar, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=8)
        ttk.Label(bar, text="block corrections:").pack(side=tk.LEFT)
        # 1.0 = no correction until the HeNe panel (or a saved file) gives the factors
        self.e_corr = {b: entry(bar, f"{b} mm", "1.0", 7) for b in BLOCKS_MM}
        ttk.Button(bar, text="HeNe correction...", command=self.open_hene_panel).pack(side=tk.LEFT, padx=6)

    def zero_from_zpd(self):
        """Zero delay from a broad-source scan through the centre burst."""
        p = filedialog.askopenfilename(parent=self, title="Broad-source scan with the centre burst",
                                       initialdir=DATA_DIR, filetypes=[("CSV files", "*.csv")])
        if not p:
            return
        pos, y = read_csv_lia(p)
        hyp = simpledialog.askstring("zero_hyp", "Reference position of the phase [mm]\n"
                                     "(within a few mm of the burst; blank = largest excursion):",
                                     parent=self)
        zero, fig = zero_delay(pos, y, float(hyp) if hyp and hyp.strip() else None)
        self.figure_window(fig, f"Zero delay: {os.path.basename(p)}")
        self.e_zero.delete(0, tk.END); self.e_zero.insert(0, f"{zero:.6f}")
        self.say(f"zero delay {zero:.6f} mm from {os.path.basename(p)}")
        self.redraw_traces()

    def psmm_from_trace(self):
        """ps per mm of wedge from the fringe period of a laser trace:
        ps_per_mm = optical period [ps] / fringe period [mm]."""
        sel = self.tree.selection()
        label = sel[0] if sel else ("none" if "none" in self.traces else None)
        if label is None:
            raise ValueError("select a trace in the list (e.g. 'none')")
        pos, y = self.traces[label]
        r = fringe_period(pos, y, plot=True, label=label)
        period_ps = self.lam_nm() / C_NM_PS           # optical period of the laser [ps]
        ps_mm = period_ps / (r["period_um"] * 1e-3)
        self.figure_window(r["fig"], f"Fringe period: {label}")
        self.e_psmm.delete(0, tk.END); self.e_psmm.insert(0, f"{ps_mm:.6f}")
        self.say(f"ps / mm = {ps_mm:.6f} from '{label}' (period {r['period_um']:.4f} um at {self.lam_nm():g} nm)")
        self.redraw_traces()

    # ---------------------------------------------------------------- 1. traces tab
    def _build_traces_tab(self, nb):
        tab = ttk.Frame(nb)
        nb.add(tab, text="1. Traces")
        side = ttk.Frame(tab, padding=6)
        side.pack(side=tk.LEFT, fill=tk.Y)
        # controls packed at the BOTTOM first: when the window is short the
        # list shrinks, the buttons stay visible
        ctrl = ttk.Frame(side)
        ctrl.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(side, text="Traces (click the box to use / show)", font=("", 9, "bold")).pack(anchor="w")
        tf = ttk.Frame(side)
        tf.pack(fill=tk.BOTH, expand=True)
        self.tree = ttk.Treeview(tf, columns=("use", "label", "block"), show="headings", height=8)
        for c, text, w in (("use", "use", 40), ("label", "label", 150), ("block", "block [ps]", 75)):
            self.tree.heading(c, text=text)
            self.tree.column(c, width=w, anchor="center" if c != "label" else "w")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tree.bind("<Button-1>", self._tree_click)

        # file buttons
        r = ttk.Frame(ctrl); r.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(r, text="Load CSV...", command=self.safe(self.load_csv)).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(r, text="Rename...", command=self.safe(self.rename)).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(r, text="Remove", command=self.remove).pack(side=tk.LEFT, fill=tk.X, expand=True)
        # selection of the traces: step 1 of the workflow
        r = ttk.Frame(ctrl); r.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(r, text="All", width=5, command=lambda: self.tick(lambda l: True)).pack(side=tk.LEFT)
        ttk.Button(r, text="None", width=6, command=lambda: self.tick(lambda l: False)).pack(side=tk.LEFT)
        ttk.Button(r, text="Positive only",
                   command=lambda: self.tick(lambda l: not is_negative(l))).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(ctrl, text="Show files", command=self.show_files).pack(fill=tk.X, pady=(4, 0))

        # viewer options (as laser_trace_viewer)
        ttk.Separator(ctrl).pack(fill=tk.X, pady=6)
        self.v_mode = tk.StringVar(value="overlay")
        r = ttk.Frame(ctrl); r.pack(fill=tk.X)
        for m in ("overlay", "grid"):
            ttk.Radiobutton(r, text=m, value=m, variable=self.v_mode,
                            command=self.redraw_traces).pack(side=tk.LEFT)
        self.v_base = tk.BooleanVar(value=False)
        self.v_norm = tk.BooleanVar(value=False)
        self.v_gridl = tk.BooleanVar(value=True)
        self.v_block = tk.BooleanVar(value=False)
        self.v_vcorr = tk.BooleanVar(value=False)
        for text, var in (("remove baseline", self.v_base), ("normalise", self.v_norm),
                          ("grid lines", self.v_gridl), ("add block delay (delay axis)", self.v_block),
                          ("divide by block correction", self.v_vcorr)):
            ttk.Checkbutton(ctrl, text=text, variable=var, command=self.redraw_traces).pack(anchor="w")
        ttk.Label(ctrl, text="x axis").pack(anchor="w", pady=(4, 0))
        self.v_xaxis = tk.StringVar(value="position")
        for text, val in (("wedge position [mm]", "position"), ("delay [ps]", "delay")):
            ttk.Radiobutton(ctrl, text=text, value=val, variable=self.v_xaxis,
                            command=self.redraw_traces).pack(anchor="w")
        ttk.Label(ctrl, text="x range (axis units, blank = auto)").pack(anchor="w", pady=(4, 0))
        r = ttk.Frame(ctrl); r.pack(fill=tk.X)
        self.e_xmin = ttk.Entry(r, width=9); self.e_xmin.pack(side=tk.LEFT)
        self.e_xmax = ttk.Entry(r, width=9); self.e_xmax.pack(side=tk.LEFT, padx=4)
        ttk.Button(r, text="Apply", width=6, command=self.redraw_traces).pack(side=tk.LEFT)

        right = ttk.Frame(tab)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig_tr, self.can_tr = figure_panel(right, name="traces")

    def _tree_click(self, event):
        """A click in the 'use' column ticks / unticks the trace."""
        row = self.tree.identify_row(event.y)
        if row and self.tree.identify_column(event.x) == "#1":
            self.use[row] = not self.use[row]
            self.refresh_tree()
            self.redraw_traces()
            return "break"                            # no change of the row selection
        return None

    def refresh_tree(self):
        """Rebuild the list, sorted by block delay (negative scans first)."""
        sel = self.tree.selection()
        self.tree.delete(*self.tree.get_children())
        try:
            lam_um = self.lam_um()
        except ValueError:
            lam_um = None
        delay = {l: block_delay_ps(l, lam_um) if lam_um else 0.0 for l in self.traces}
        for l in sorted(self.traces, key=lambda l: (delay[l], l)):
            self.tree.insert("", tk.END, iid=l, values=("☑" if self.use[l] else "☐", l,
                                                        f"{delay[l]:+.3f}" if lam_um else "?"))
        self.tree.selection_set([s for s in sel if s in self.traces])

    def tick(self, rule):
        """Tick the traces for which rule(label) is True."""
        for l in self.traces:
            self.use[l] = bool(rule(l))
        self.refresh_tree()
        self.redraw_traces()

    def _unique(self, label, existing):
        """label, or 'label #2', '#3' ... if it exists already."""
        out, k = label, 2
        while out in existing:
            out, k = f"{label} #{k}", k + 1
        return out

    def load_csv(self):
        chosen = filedialog.askopenfilenames(parent=self, title="Lock-in scans (CSV)",
                                             initialdir=DATA_DIR, filetypes=[("CSV files", "*.csv")])
        for p in chosen:
            try:
                pos, y = read_csv_lia(p)
            except Exception as e:                    # noqa: BLE001
                print(f"skipped {p}: {e}")
                continue
            label = self._unique(label_from_filename(p), self.traces)
            self.traces[label] = (pos, y)
            self.paths[label] = os.path.abspath(p)
            self.use[label] = True
        self.refresh_tree()
        self.redraw_traces()
        self.say(f"{len(self.traces)} traces loaded "
                 f"({sum(map(is_negative, self.traces))} with negative delay)")

    def rename(self):
        """New label for the selected trace (the label sets blocks, sign and repeat)."""
        sel = self.tree.selection()
        if not sel:
            raise ValueError("select a trace in the list")
        old = sel[0]
        new = simpledialog.askstring("Rename", "Label (e.g. '6+19 mm', '6 mm (3)', '13 mm_neg'):",
                                     initialvalue=old, parent=self)
        if not new or new == old:
            return
        new = self._unique(new.strip(), self.traces)
        for d in (self.traces, self.paths, self.use):
            if old in d:
                d[new] = d.pop(old)
        self.refresh_tree()
        self.tree.selection_set(new)
        self.redraw_traces()

    def remove(self):
        for l in self.tree.selection():
            for d in (self.traces, self.paths, self.use):
                d.pop(l, None)
        self.refresh_tree()
        self.redraw_traces()

    def show_files(self):
        print("---- traces (* = ticked):")
        for l in self.traces:
            print(f"  {'*' if self.use[l] else ' '} {l:<20s} {self.paths.get(l, '')}")

    def selected_traces(self):
        """The ticked traces: the ones used by the envelope and the spectrum."""
        return {l: self.traces[l] for l in self.traces if self.use[l]}

    def _xlim(self):
        try:
            lo, hi = float(self.e_xmin.get()), float(self.e_xmax.get())
            return (lo, hi) if hi > lo else None
        except ValueError:
            return None

    def redraw_traces(self, *_):
        """Viewer: the ticked traces with the chosen options."""
        fig = self.fig_tr
        fig.clear()
        curves = []
        try:
            z, psmm, lam_um, corr = self.zero_mm(), self.ps_per_mm(), self.lam_um(), self.corr()
        except ValueError as e:
            self.say(str(e))
            return
        for label, (pos, y) in self.selected_traces().items():
            x = np.asarray(pos, float)
            y = np.asarray(y, float)
            name = label
            if self.v_xaxis.get() == "delay":
                x = (x - z) * psmm
                if self.v_block.get():
                    b = block_delay_ps(label, lam_um)
                    x = x + b
                    name += f"  ({b:+.3f} ps)"
            if self.v_vcorr.get():
                c = block_correction(label, corr)
                if c != 1.0:
                    y = correct_oscillation(y, c)
                    name += f"  (/{c:.3f})"
            if self.v_base.get():
                y = y - np.nanmean(y)
            if self.v_norm.get():
                y = y / (np.nanmax(np.abs(y)) or 1.0)
            curves.append((x, y, name))

        def style(ax):
            ax.set_xlabel("delay [ps]" if self.v_xaxis.get() == "delay" else "wedge position [mm]")
            ax.set_ylabel("R [norm.]" if self.v_norm.get() else "lock-in R")
            ax.grid(self.v_gridl.get(), alpha=0.3)
            lim = self._xlim()
            if lim:
                ax.set_xlim(*lim)
        if not curves:
            ax = fig.add_subplot(111)
            ax.set_title("no trace ticked")
            style(ax)
        elif self.v_mode.get() == "overlay":
            ax = fig.add_subplot(111)
            for x, y, name in curves:
                ax.plot(x, y, lw=1.0, label=name)
            ax.legend(fontsize=7, ncol=2)
            style(ax)
        else:
            n = len(curves)
            ncols = 2 if n > 1 else 1
            nrows = int(np.ceil(n / ncols))
            for k, (x, y, name) in enumerate(curves):
                ax = fig.add_subplot(nrows, ncols, k + 1)
                ax.plot(x, y, lw=1.0, color="tab:blue")
                ax.set_title(name, fontsize=8)
                style(ax)
        fig.tight_layout()
        self.can_tr.draw_idle()

    # ---------------------------------------------------------------- 2. HeNe panel
    def open_hene_panel(self):
        """Panel for the intensity correction of the blocks from HeNe scans.
        With a HeNe (infinite coherence) the fringe amplitude must be the same
        with and without blocks: amplitude ratio (blocks / none) = losses of
        the blocks. Repeats "(3)" are compared with "none (3)"."""
        if self.hene_win is not None and self.hene_win.winfo_exists():
            self.hene_win.lift()
            return
        top = tk.Toplevel(self)
        top.title("HeNe correction of the blocks")
        top.geometry("980x540")
        self.hene_win = top
        bar = ttk.Frame(top, padding=4)
        bar.pack(fill=tk.X)
        ttk.Button(bar, text="Load HeNe CSV...", command=self.safe(self.hene_load)).pack(side=tk.LEFT)
        ttk.Button(bar, text="Clear", command=self.hene_clear).pack(side=tk.LEFT, padx=4)
        self.v_hene_plot = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="debug plot of every fit", variable=self.v_hene_plot).pack(side=tk.LEFT, padx=8)
        ttk.Button(bar, text="Compute", command=self.safe(self.hene_compute)).pack(side=tk.LEFT)
        ttk.Button(bar, text="Use these corrections", command=self.safe(self.hene_use)).pack(side=tk.LEFT, padx=8)
        ttk.Button(bar, text="Save corrections...", command=self.safe(self.corr_save)).pack(side=tk.LEFT)
        ttk.Button(bar, text="Load corrections...", command=self.safe(self.corr_load)).pack(side=tk.LEFT, padx=4)
        cols = ("label", "A_fit", "baseline", "ratio_A", "ratio_base", "product")
        heads = ("label", "fringe amplitude A", "baseline", "A / A(none)", "baseline / baseline(none)",
                 "product of single blocks")
        self.hene_tree = ttk.Treeview(top, columns=cols, show="headings")
        for c, h in zip(cols, heads):
            self.hene_tree.heading(c, text=h)
            self.hene_tree.column(c, width=150 if c != "label" else 130, anchor="center")
        self.hene_tree.pack(fill=tk.BOTH, expand=True, padx=4)
        self.hene_summary = ttk.Label(top, text="Load the HeNe scans (none, none (3), 6 mm, 6 mm (3) ...) "
                                                "and press Compute.", padding=6)
        self.hene_summary.pack(fill=tk.X)
        self.hene_corr = None
        self.hene_refresh()

    def hene_load(self):
        chosen = filedialog.askopenfilenames(parent=self.hene_win, title="HeNe scans (CSV)",
                                             initialdir=DATA_DIR, filetypes=[("CSV files", "*.csv")])
        for p in chosen:
            label = self._unique(label_from_filename(p), self.hene_traces)
            self.hene_traces[label] = read_csv_lia(p)
            self.hene_paths[label] = os.path.abspath(p)
        self.hene_refresh()

    def hene_clear(self):
        self.hene_traces.clear(); self.hene_paths.clear()
        self.hene_corr = None
        self.hene_refresh()

    def hene_refresh(self, res=None):
        """Table of the HeNe scans, with the results when available."""
        t = self.hene_tree
        t.delete(*t.get_children())
        for l in sorted(self.hene_traces, key=lambda l: (sum(block_list(l)), l)):
            r = (res or {}).get(l)
            vals = [l] + (["", "", "", "", ""] if r is None else
                          [f"{r['A_fit']:.4e}", f"{r['baseline']:.4e}", f"{r['ratio_A']:.4f}",
                           f"{r['ratio_base']:.4f}", f"{r['product']:.4f}"])
            t.insert("", tk.END, values=vals)

    def hene_compute(self):
        """Amplitude of every HeNe scan, ratio to the scan without blocks of the
        same pass, correction of each block = mean of its single-block ratios
        over the passes. The column 'product' is the prediction for the
        combinations (e.g. 6+19 mm = corr 6 x corr 19), to check the model."""
        if not self.hene_traces:
            raise ValueError("load the HeNe scans first")
        res = {}
        for l, (pos, y) in self.hene_traces.items():
            res[l] = fringe_period(pos, y, plot=self.v_hene_plot.get(), label=l)
            if res[l]["fig"] is not None:
                self.figure_window(res[l]["fig"], f"HeNe: {l}")
        for l, r in res.items():
            ref = "none (3)" if "(3)" in l else "none"      # reference of the same pass
            if ref not in res:
                ref = "none"
            if ref in res:
                r["ratio_A"] = r["A_fit"] / res[ref]["A_fit"]
                r["ratio_base"] = r["baseline"] / res[ref]["baseline"]
            else:
                r["ratio_A"] = r["ratio_base"] = np.nan
        corr = {}
        for b in BLOCKS_MM:                           # single-block scans of every pass
            vals = [r["ratio_A"] for l, r in res.items() if block_list(l) == [b]]
            corr[b] = float(np.nanmean(vals)) if vals else np.nan
        for l, r in res.items():
            r["product"] = float(np.prod([corr.get(b, np.nan) for b in block_list(l)])) if block_list(l) else 1.0
        self.hene_corr = corr
        self.hene_refresh(res)
        if "none" not in res:
            self.hene_summary.config(text="no 'none' scan: the ratios cannot be computed (rename a trace?)")
            return
        txt = "corrections (mean over the passes): " + ", ".join(f"{b} mm = {c:.4f}" for b, c in corr.items())
        self.hene_summary.config(text=txt + "   -> 'Use these corrections' to copy them to the calibration bar")
        print(txt)

    def hene_use(self):
        if not self.hene_corr:
            raise ValueError("press Compute first")
        for b, c in self.hene_corr.items():
            if np.isfinite(c):
                self.e_corr[b].delete(0, tk.END)
                self.e_corr[b].insert(0, f"{c:.4f}")
        self.say("block corrections set from the HeNe scans: "
                 + ", ".join(f"{b} mm {c:.4f}" for b, c in self.corr().items()))
        self.redraw_traces()

    def corr_save(self):
        """Text file 'block_mm factor', one block per line."""
        p = filedialog.asksaveasfilename(parent=self.hene_win, title="Save block corrections",
                                         defaultextension=".txt", initialdir=DATA_DIR,
                                         filetypes=[("Text", "*.txt")])
        if p:
            c = self.corr()
            np.savetxt(p, np.column_stack([list(c), list(c.values())]), fmt=["%d", "%.6f"],
                       header="block_mm  correction (HeNe amplitude with block / without)")
            self.say(f"corrections saved to {p}")

    def corr_load(self):
        p = filedialog.askopenfilename(parent=self.hene_win, title="Load block corrections",
                                       initialdir=DATA_DIR, filetypes=[("Text", "*.txt")])
        if p:
            for b, c in np.atleast_2d(np.loadtxt(p)):
                if int(b) in self.e_corr:
                    self.e_corr[int(b)].delete(0, tk.END)
                    self.e_corr[int(b)].insert(0, f"{c:.4f}")
            self.say(f"corrections loaded from {p}")
            self.redraw_traces()

    # ---------------------------------------------------------------- 3. envelope tab
    def _build_envelope_tab(self, nb):
        tab = ttk.Frame(nb)
        nb.add(tab, text="2. Envelope")
        side = ttk.Frame(tab, padding=6)
        side.pack(side=tk.LEFT, fill=tk.Y)
        f = ttk.LabelFrame(side, text="Amplitude of each scan", padding=4)
        f.pack(fill=tk.X)
        self.v_method = tk.StringVar(value="fit")
        ttk.Radiobutton(f, text="cosine fit", value="fit", variable=self.v_method).pack(anchor="w")
        ttk.Radiobutton(f, text="energy of the spectral peak", value="energy", variable=self.v_method).pack(anchor="w")
        self.v_corr = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="divide by block correction", variable=self.v_corr).pack(anchor="w")
        f = ttk.LabelFrame(side, text="Envelope samples", padding=4)
        f.pack(fill=tk.X, pady=4)
        self.v_quant = tk.StringVar(value="vis")
        ttk.Radiobutton(f, text="visibility A / mean", value="vis", variable=self.v_quant).pack(anchor="w")
        ttk.Radiobutton(f, text="amplitude A", value="amp", variable=self.v_quant).pack(anchor="w")
        f = ttk.LabelFrame(side, text="Envelope fit", padding=4)
        f.pack(fill=tk.X)
        r = ttk.Frame(f); r.pack(fill=tk.X)
        ttk.Label(r, text="model").pack(side=tk.LEFT)
        self.v_model = tk.StringVar(value="real")
        ttk.Combobox(r, textvariable=self.v_model, state="readonly", width=11,
                     values=list(BASE_MODELS) + ["real", "auto"]).pack(side=tk.LEFT, padx=4)
        self.v_centre = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="fit the centre too", variable=self.v_centre).pack(anchor="w")
        ttk.Label(f, text="reference spectrum (model 'real', overlay):").pack(anchor="w", pady=(4, 0))
        r = ttk.Frame(f); r.pack(fill=tk.X)
        self.e_ref = ttk.Entry(r, width=28)
        self.e_ref.insert(0, r"C:\Users\marti\Desktop\Lab_temp\CUNY\YVO\20261124_enhanced_res_test\025mm_slit\ref_spectrum.txt")
        self.e_ref.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(r, text="...", width=3, command=self.browse_ref).pack(side=tk.LEFT)
        ttk.Button(side, text="Compute envelope", command=self.safe(self.compute_envelope)).pack(fill=tk.X, pady=(8, 2))
        ttk.Button(side, text="Refit only", command=self.safe(self.refit_envelope)).pack(fill=tk.X)
        ttk.Button(side, text="Fit figures of all scans", command=self.safe(self.all_fit_figures)).pack(fill=tk.X, pady=2)
        ttk.Button(side, text="Save samples...", command=self.safe(self.save_samples)).pack(fill=tk.X)
        ttk.Label(side, text="samples (double click: fit figure)").pack(anchor="w", pady=(8, 0))
        tf = ttk.Frame(side)
        tf.pack(fill=tk.BOTH, expand=True)
        cols = ("label", "tau", "vis", "r2")
        self.rows_tree = ttk.Treeview(tf, columns=cols, show="headings", height=8)
        for c, h, w in zip(cols, ("scan", "delay [ps]", "vis", "R²"), (110, 70, 60, 55)):
            self.rows_tree.heading(c, text=h)
            self.rows_tree.column(c, width=w, anchor="center")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.rows_tree.yview)
        self.rows_tree.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.rows_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.rows_tree.bind("<Double-1>", self.safe(self.row_figure))
        right = ttk.Frame(tab)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.env_result = ttk.Label(right, text="", padding=4, font=("", 10, "bold"))
        self.env_result.pack(side=tk.TOP, fill=tk.X)
        self.fig_env, self.can_env = figure_panel(right, name="envelope")

    def browse_ref(self):
        p = filedialog.askopenfilename(parent=self, title="Reference spectrum (wavelength, counts)",
                                       initialdir=DATA_DIR, filetypes=[("Text", "*.txt"), ("All", "*.*")])
        if p:
            self.e_ref.delete(0, tk.END)
            self.e_ref.insert(0, p)

    def reference(self):
        """Reference spectrum dict, or None if the entry is empty / missing."""
        p = self.e_ref.get().strip()
        return spectrum_from_file(p) if p and os.path.isfile(p) else None

    def models(self):
        """Envelope models; 'real' only with a reference spectrum (cached by file)."""
        m = dict(BASE_MODELS)
        p = self.e_ref.get().strip()
        if p and os.path.isfile(p):
            if p not in self._real_cache:
                self._real_cache[p] = env_real(spectrum_from_file(p))
            m["real"] = self._real_cache[p]
        return m

    def compute_envelope(self):
        """Step 3: amplitude of every ticked scan -> samples -> envelope fit."""
        traces = self.selected_traces()
        if not traces:
            raise ValueError("no trace ticked in the Traces tab")
        self.rows = envelope_samples(traces, self.zero_mm(), self.ps_per_mm(), self.lam_um(), self.f0_thz(),
                                     fit=self.v_method.get() == "fit",
                                     corr=self.corr() if self.v_corr.get() else None)
        t = self.rows_tree
        t.delete(*t.get_children())
        for k, d in enumerate(self.rows):
            t.insert("", tk.END, iid=str(k), values=(d["label"], f"{d['tau_ps']:.3f}",
                                                    f"{d['vis']:.4f}", f"{d['r2']:.3f}"))
        self.refit_envelope()

    def refit_envelope(self):
        """Envelope fit (and figure) on the samples already computed:
        changing model / quantity does not need the scans again."""
        if not self.rows:
            raise ValueError("press 'Compute envelope' first")
        models = self.models()
        model = self.v_model.get()
        if model == "real" and "real" not in models:
            raise ValueError("model 'real' needs the reference spectrum file")
        q = self.v_quant.get()
        try:
            self.env_fit = fit_envelope(self.rows, model, self.v_centre.get(), q, models)
            e = self.env_fit
            self.env_result.config(text=f"{e['model']} fit: a = {e['a']:.4f}, tc = {e['tc_ps']:.3f} ± "
                                        f"{e['tc_err_ps']:.3f}   ->   FWHM {e['fwhm_ghz']:.2f} GHz = "
                                        f"{e['fwhm_pm']:.2f} pm   (rms {e['rms']:.4f})")
        except RuntimeError as err:
            self.env_fit = None
            self.env_result.config(text=str(err))
        # figure: scans on the delay axis (left), samples + fit (right)
        fig = self.fig_env
        fig.clear()
        a1, a2 = fig.subplots(1, 2)
        for d in self.rows:
            a1.plot(d["tau"], d["y"] / d["mean"], lw=0.5, label=d["label"])
        a1.set_xlabel("delay τ [ps]"); a1.set_ylabel("R / <R>")
        a1.set_title("measured scans on the delay axis"); a1.legend(fontsize=6, ncol=2); a1.grid(alpha=0.3)
        t = np.array([d["tau_ps"] for d in self.rows])
        v = np.array([d[q] for d in self.rows])
        err = np.array([d["vis_err" if q == "vis" else "amp_err"] for d in self.rows])
        a2.errorbar(t, v, yerr=np.where(np.isfinite(err), err, 0), fmt="bo", capsize=3,
                    label="visibility of each scan" if q == "vis" else "amplitude of each scan")
        for d, vv in zip(self.rows, v):
            a2.annotate(d["label"], (d["tau_ps"], vv), textcoords="offset points", xytext=(4, 6), fontsize=7)
        if self.env_fit is not None:
            e = self.env_fit
            tt = np.linspace(min(0, t.min()) - 0.1 * np.ptp(t), t.max() + 0.1 * np.ptp(t), 500)
            a2.plot(tt, e["func"](tt, *e["params"]), "r--",
                    label=f"{e['model']} fit, FWHM {e['fwhm_ghz']:.2f} GHz = {e['fwhm_pm']:.1f} pm")
        a2.set_xlabel("central delay of the scan [ps]")
        a2.set_ylabel("fringe visibility A / <R>" if q == "vis" else "fringe amplitude A")
        a2.set_title("envelope samples and fit"); a2.legend(fontsize=8); a2.grid(alpha=0.3)
        fig.tight_layout()
        self.can_env.draw_idle()
        self.say(f"envelope: {len(self.rows)} samples, delays {t.min():.2f} .. {t.max():.2f} ps")

    def row_figure(self, *_):
        """Debug figure of the double-clicked scan."""
        sel = self.rows_tree.selection()
        if sel:
            d = self.rows[int(sel[0])]
            self.figure_window(plot_fringe_fit(d), f"Fringe fit: {d['label']}")

    def all_fit_figures(self):
        if not self.rows:
            raise ValueError("press 'Compute envelope' first")
        for d in self.rows:
            self.figure_window(plot_fringe_fit(d), f"Fringe fit: {d['label']}")

    def save_samples(self):
        """Text file with one line per scan: label, delay, amplitude, mean, visibility."""
        if not self.rows:
            raise ValueError("press 'Compute envelope' first")
        p = filedialog.asksaveasfilename(parent=self, title="Save envelope samples", defaultextension=".txt",
                                         initialdir=DATA_DIR, filetypes=[("Text", "*.txt")])
        if not p:
            return                                    # the dialog already asked before overwriting
        with open(p, "w") as fh:
            fh.write(f"# zero {self.zero_mm()} mm, {self.ps_per_mm()} ps/mm, lambda {self.lam_nm()} nm, "
                     f"method {self.rows[0]['method']}, corrections {self.corr() if self.v_corr.get() else 'none'}\n")
            fh.write("# label\ttau_ps\tamp\tmean\tvis\tf_thz\n")
            for d in self.rows:
                fh.write(f"{d['label']}\t{d['tau_ps']:.6f}\t{d['amp']:.6e}\t{d['mean']:.6e}\t"
                         f"{d['vis']:.6f}\t{d['f_thz']:.6f}\n")
        self.say(f"samples saved to {p}")

    # ---------------------------------------------------------------- 4. spectrum tab
    def _build_spectrum_tab(self, nb):
        tab = ttk.Frame(nb)
        nb.add(tab, text="3. Spectrum")
        side = ttk.Frame(tab, padding=6)
        side.pack(side=tk.LEFT, fill=tk.Y)
        f = ttk.LabelFrame(side, text="Delays used", padding=4)
        f.pack(fill=tk.X)
        self.v_spmode = tk.StringVar(value="all")
        ttk.Radiobutton(f, text="all ticked scans (± delays)", value="all",
                        variable=self.v_spmode).pack(anchor="w")
        ttk.Radiobutton(f, text="symmetrise the positive delays", value="symmetrise",
                        variable=self.v_spmode).pack(anchor="w")
        f = ttk.LabelFrame(side, text="Transform", padding=4)
        f.pack(fill=tk.X, pady=4)
        r = ttk.Frame(f); r.pack(fill=tk.X)
        self.v_uniform = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="uniform grid, step [ps]", variable=self.v_uniform).pack(side=tk.LEFT)
        self.e_dt = ttk.Entry(r, width=6); self.e_dt.insert(0, "0.5"); self.e_dt.pack(side=tk.LEFT)
        r = ttk.Frame(f); r.pack(fill=tk.X, pady=2)
        self.e_thr = entry(r, "sign threshold (× peak)", "0.03", 6)
        r = ttk.Frame(f); r.pack(fill=tk.X, pady=2)
        ttk.Label(r, text="apodisation").pack(side=tk.LEFT, padx=(6, 2))
        self.v_apod = tk.StringVar(value="none")
        ttk.Combobox(r, textvariable=self.v_apod, state="readonly", width=9,
                     values=["none", "hamming", "hann", "triangle", "gaussian"]).pack(side=tk.LEFT)
        r = ttk.Frame(f); r.pack(fill=tk.X, pady=2)
        self.e_span = entry(r, "frequency span ± [THz]", "0.15", 6)
        ttk.Label(side, text="uses the samples of the Envelope tab\n(same visibility / amplitude choice)",
                  foreground="gray40").pack(anchor="w", pady=4)
        ttk.Button(side, text="Compute spectrum", command=self.safe(self.compute_spectrum)).pack(fill=tk.X, pady=4)
        right = ttk.Frame(tab)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.sp_result = ttk.Label(right, text="", padding=4, font=("", 10, "bold"))
        self.sp_result.pack(side=tk.TOP, fill=tk.X)
        self.fig_sp, self.can_sp = figure_panel(right, name="spectrum")

    def compute_spectrum(self):
        """Step 4: delay set (all or symmetrised) -> optional uniform grid ->
        sign of the side lobes -> apodisation -> transform -> spectrum vs λ."""
        if not self.rows:
            raise ValueError("compute the envelope first (Envelope tab)")
        q = self.v_quant.get()
        tau = np.array([d["tau_ps"] for d in self.rows])
        g = np.array([d[q] for d in self.rows])
        mode = self.v_spmode.get()
        note = ""
        if mode == "all" and not np.any(tau < -1.0):  # ~0 for the none scans, < -1 ps only with _neg scans
            raise ValueError("no negative delays among the ticked scans: tick the '_neg' scans "
                             "or choose 'symmetrise the positive delays'")
        if mode == "symmetrise" and np.any(tau < -1.0):
            note = "  (negative delays ignored)"
        tau_s, g_s = delay_set(tau, g, mode)          # samples that go into the transform
        tau_max = float(np.max(np.abs(tau_s)))
        uniform = self.v_uniform.get()
        if uniform:                                   # interpolate first, then the sign (as the script)
            dt = self.num(self.e_dt, "grid step")
            tau_t = np.arange(-tau_max, tau_max + dt / 2, dt)
            g_t = np.interp(tau_t, tau_s, g_s)
        else:
            tau_t, g_t = tau_s, g_s
        thr = self.num(self.e_thr, "sign threshold")
        g_signed = sign_lobes(tau_t, g_t, thr)
        kind = self.v_apod.get()
        g_apod = g_signed * apodisation(tau_t, kind, tau_max)
        span = self.num(self.e_span, "frequency span")
        dnu = np.linspace(-span, span, 3001)          # around the carrier [THz]
        S = transform_envelope(tau_t, g_apod, dnu, uniform)
        f0 = float(np.nanmean([d["f_thz"] for d in self.rows]))   # carrier from the fringe fits
        lam = C_NM_PS / (f0 + dnu)                    # wavelength axis (narrow band: no Jacobian)
        fwhm_thz = _fwhm_crossings(dnu, S)
        to_pm = C_NM_PS / f0 ** 2 * 1e3               # THz -> pm
        res_pm = to_pm / (2 * tau_max)                # resolution limit 1 / (2 tau_max)
        print(f"spectrum ({mode}, {'uniform' if uniform else 'measured delays'}, apodisation {kind}): "
              f"{len(tau_s)} samples, tau_max {tau_max:.2f} ps, FWHM {fwhm_thz * 1e3:.2f} GHz = "
              f"{fwhm_thz * to_pm:.2f} pm, limit {res_pm:.1f} pm")
        print("  negative samples at delays [ps]:", np.round(np.sort(tau_t[g_signed < 0]), 2))
        self.sp_result.config(text=f"FWHM {fwhm_thz * 1e3:.2f} GHz = {fwhm_thz * to_pm:.2f} pm   |   "
                                   f"τmax {tau_max:.2f} ps -> limit 1/(2τmax) = {res_pm:.1f} pm   |   "
                                   f"{len(tau_s)} samples{note}")

        fig = self.fig_sp
        fig.clear()
        a1, a2, a3 = fig.subplots(1, 3)
        # a1: sign assignment (debug)
        neg = g_signed < 0
        a1.plot(tau_t, g_t, "-", color="0.7", lw=0.8, label="|γ|")
        if uniform:
            a1.plot(tau_s, g_s, "o", color="0.5", ms=4, mfc="none", label="samples")
        a1.plot(tau_t[~neg], g_signed[~neg], "bo", ms=4, label="kept positive")
        a1.plot(tau_t[neg], g_signed[neg], "ro", ms=4, label="flipped negative")
        a1.axhline(thr * np.max(g_t), color="k", ls=":", lw=1, label=f"threshold {thr:.0%}")
        a1.axhline(0, color="k", lw=0.5)
        change = np.where(np.diff(np.sign(g_signed)) != 0)[0]   # zeros of the signed envelope
        for k in change:
            a1.axvline(0.5 * (tau_t[k] + tau_t[k + 1]), color="g", ls="--", lw=0.8)
        if not uniform:
            for t, v in zip(tau_t, g_signed):
                a1.annotate(f"{t:.1f}", (t, v), textcoords="offset points", xytext=(0, 5), fontsize=6, ha="center")
        a1.set_xlabel("delay [ps]"); a1.set_ylabel("signed envelope γ")
        a1.set_title("sign assignment (green: zeros)", fontsize=10); a1.legend(fontsize=7); a1.grid(alpha=0.3)
        # a2: what is transformed
        a2.plot(tau_t, g_signed, "bo-" if not uniform else "b-", ms=3, lw=0.8, label="signed envelope")
        if kind != "none":
            a2.plot(tau_t, g_apod, "--", color="C1", lw=0.8, label=f"apodised ({kind})")
        a2.axhline(0, color="k", lw=0.5)
        a2.set_xlabel("delay [ps]"); a2.set_title(f"transformed ({mode})", fontsize=10)
        a2.legend(fontsize=7); a2.grid(alpha=0.3)
        # a3: spectrum with the reference
        a3.plot(lam, S, "C0", label="from the envelope")
        ref = self.reference()
        if ref is not None:
            a3.plot(ref["wvl_nm"], ref["S_wl"] / np.max(ref["S_wl"]), "k:", label="reference")
        a3.set_xlim(lam.min(), lam.max())
        a3.set_xlabel("wavelength [nm]"); a3.set_ylabel("S (norm.)")
        a3.set_title(f"carrier {f0:.3f} THz = {C_NM_PS / f0:.3f} nm", fontsize=10)
        a3.legend(fontsize=7); a3.grid(alpha=0.3)
        fig.tight_layout()
        self.can_sp.draw_idle()
        self.say(f"spectrum computed: {mode}, {len(tau_s)} samples{note}")


if __name__ == "__main__":
    App().mainloop()
