#---------------------------------------------
# General analysis code
#---------------------------------------------
#%% General definitions
from instruments.hyperspectral import barycenter_map
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches
from tkinter import Tk, filedialog
import pandas as pd
from scipy.interpolate import interp1d


# Open dialog window to select npz file 
def select_npz_file():
    root = Tk()
    root.withdraw()  # Hide the main Tkinter window

    file_path = filedialog.askopenfilename(
        title="Select an NPZ file",
        filetypes=[("NumPy compressed files", "*.npz")]
    )

    root.destroy()
    return file_path

# Select csv file

def select_csv_file():
    root = Tk()
    # root.withdraw()  # Hide the main Tkinter window

    file_path = filedialog.askopenfilename(
        title="Select a CSV file",
        filetypes=[("CSV files", "*.csv")]
    )

    # Check if a file was selected
    if file_path:
        print("Selected file:", file_path)
    else:
        print("No file selected")

    root.destroy()
    return file_path


# Load npz file 
def _load_meas_npz(path):
    with np.load(path, allow_pickle=True) as d:
        files = set(d.files)
        meta = {}
        bg = np.asarray(d["background"], np.float32) if "background" in files else None
        bg_sub = bool(d["background_subtracted"]) if "background_subtracted" in files else False
        if  not bg_sub:
            bkg = bg
        else:
            bkg = None
        if "metadata" in files:
            try:
                meta = dict(d["metadata"].item())
            except Exception:  # noqa: BLE001
                meta = {}
        if "raw_interferogram" in files:
            raw = np.asarray(d["raw_interferogram"], np.float32)
        elif "raw_interferograms" in files:
            raw = np.asarray(d["raw_interferograms"][0], np.float32)
        else:
            raise ValueError("no 'raw_interferogram' in this .npz "
                             "(re-acquire with raw saved).")
        applied = bool(meta.get("motor_calibration_applied", False))
        pos, cal = None, False
        if applied and "twins_positions_calibrated_mm" in files:
            pos, cal = np.asarray(d["twins_positions_calibrated_mm"], float), True
        elif applied and "raw_positions_calibrated" in files:
            pos, cal = np.asarray(d["raw_positions_calibrated"][0], float), True
        elif "twins_positions_mm" in files:
            pos, cal = np.asarray(d["twins_positions_mm"], float), False
        elif "raw_positions" in files:
            pos, cal = np.asarray(d["raw_positions"][0], float), False
        wl = np.asarray(d["wavelengths"], float).ravel() if "wavelengths" in files else None
    if raw.ndim != 3:
        raise ValueError(f"raw_interferogram must be 3-D (n_pos,h,w); got {raw.shape}.")
    if pos is None:
        pos = np.arange(raw.shape[0], dtype=float)
    return dict(raw=raw, pos=pos, bkg=bkg, cal=bool(cal), wl=wl)


def _load_cube(path, map_index=None):
    """Load ONE spectral cube (n_freq, h, w). Supports per-position files
    (`spectrum_cube`) and whole-cube files (`spectrum_cubes` stacked over z,
    selected by `map_index`)."""
    with np.load(path, allow_pickle=True) as d:
        if "spectrum_cube" in d.files:
            F = np.asarray(d["spectrum_cube"], dtype=np.float32)
            if "wavelengths" in d.files:
                wvl = np.asarray(d["wavelengths"], dtype=np.float32)
            return F, wvl
        if "spectrum_cubes" in d.files:
            if "wavelengths" in d.files:
                wvl = np.asarray(d["wavelengths"], dtype=np.float32)
            return np.asarray(d["spectrum_cubes"][map_index or 0], dtype=np.float32), wvl
 
    return None



def barycenter_index(sig):
    """Index of the intensity barycentre of a 1-D interferogram."""
    w2 = np.asarray(sig, dtype=float) ** 2
    k = np.arange(w2.size, dtype=float)
    c = int(round(float((k * w2).sum() / (w2.sum() + 1e-30))))
    return min(max(c, 0), w2.size - 1)


def FourierInv(t, s, nu):
    
    """
    Calculates the inverse-sign Fourier transform over the frequency
    domain defined by nu.

    Parameters
    ----------
    t : array_like
        Time-domain sampling points.
    s : array_like
        Signal values.
    nu : array_like
        Frequency-domain sampling points.

    Returns
    -------
    four : ndarray
        Transform evaluated at each frequency in nu.
    """

    # Force inputs to 1D arrays
    t = np.asarray(t).flatten()
    s = np.asarray(s).flatten()
    nu = np.asarray(nu).flatten()

    # Sampling step in the time domain
    Dt = np.diff(t)
    Dt = np.append(Dt, Dt[-1])

    # Matrix method
    four = (Dt * s) @ np.exp(1j * 2 * np.pi * np.outer(t, nu))

    return four


def FourierDir(t, s, nu):
    """
    Calculates the Fourier transform over the frequency domain defined by nu.
    The corresponding inverse Fourier transform is FourierInv.

    Parameters
    ----------
    t : array_like
        Time-domain sampling points.
    s : array_like
        Signal values.
    nu : array_like
        Frequency-domain sampling points.

    Returns
    -------
    four : ndarray
        Fourier transform evaluated at each frequency in nu.
    """

    # Force inputs to be 1D arrays
    t = np.asarray(t).flatten()
    s = np.asarray(s).flatten()
    nu = np.asarray(nu).flatten()

    # Sampling step in the time domain
    Dt = np.diff(t)
    Dt = np.append(Dt, Dt[-1])

    # Matrix method
    four = (Dt * s) @ np.exp(-1j * 2 * np.pi * np.outer(t, nu))

    return four

def read_csv_spectra(filepath):
    # read the fields of csv file saved when exporting average spectra  
    spec = pd.read_csv(filepath)
        # Extract the columns
    wvl = spec['wavelength_um'] # in um 
    spec_roi = spec['ROI1']
    return wvl, spec_roi

# Read csv file associated with interferograms of single twins scan 
def read_csv_interf(filepath):
    data = pd.read_csv(filepath)
    pos = data["position_mm"]
    interf = data["interferogram"]
    return pos, interf

# Read csv file from lockin amplifier live screen
def read_csv_R(filepath):
    data = pd.read_csv(filepath)
    t = data["time_s"]
    R = data["value"]
    return t, R

# Read csv file from lockin amplifier scan
def read_csv_lia(filepath):
    data = pd.read_csv(filepath)
    pos = data["position_mm"]
    interf = data["r"]
    return pos, interf

#%%
data1_path = select_npz_file()
data1 = _load_meas_npz(data1_path) 
data2_path = select_npz_file()
data2 = _load_meas_npz(data2_path) 
data3_path = select_npz_file()
data3 = _load_meas_npz(data3_path) 
data_pol_path = select_npz_file()
data_pol = _load_meas_npz(data_pol_path) 

data12_path = select_npz_file()
data12 = _load_meas_npz(data12_path) 
data22_path = select_npz_file()
data2 = _load_meas_npz(data22_path) 
data32_path = select_npz_file()
data32_path = _load_meas_npz(data32_path) 
data_pol2_path = select_npz_file()
data_pol2 = _load_meas_npz(data_pol2_path) 
# %% Plotting
plt.figure()
fig, (ax1, ax2) = plt.subplots(1, 2)

ax1.imshow(np.mean(data1["raw"], axis=0), cmap="gray")
ax1.set_title("First scene")

ax2.imshow(np.mean(data12["raw"], axis=0), cmap="gray")
ax2.set_title("Second scene")

plt.show()
# %% Equalisation of the background
# no polariser and laminas must have same background, polariser must have half.
# from matplotlib.widgets import RectangleSelector


# ROI selection for background equalisation in the 4 average images
fig, ax_ROI = plt.subplots()
imageAve = np.mean(data1["raw"], axis=0)
image = ax_ROI.imshow(imageAve, cmap='gray', origin='upper')
x0 = 1010       # x-coordinate of bottom-left vertex
y0 = 350       # y-coordinate of bottom-left vertex
width = 100    # rectangle width in pixels
height = 50   # rectangle height in pixels
rect = patches.Rectangle(
    (x0, y0),
    width,
    height,
    linewidth=2,
    edgecolor='red',
    facecolor='none'
)

ax_ROI.add_patch(rect)
plt.show()


bkg1 = np.mean(data1["raw"][:, y0:y0+height, x0:x0+width])
print(f"Mean intensity of ROI in M1 = {bkg1:.4f}")

bkg2 = np.mean(data2["raw"][:, y0:y0+height, x0:x0+width])
print(f"Mean intensity of ROI in M2 = {bkg2:.4f}")

bkg3 = np.mean(data3["raw"][:, y0:y0+height, x0:x0+width])
print(f"Mean intensity of ROI in M3 = {bkg3:.4f}")

bkgpol = np.mean(data_pol["raw"][:, y0:y0+height, x0:x0+width])
print(f"Mean intensity of ROI with polariser = {bkgpol:.4f}")


fig, ax_ROI2 = plt.subplots()
imageAve2 = np.mean(data12["raw"], axis=0)
image = ax_ROI2.imshow(imageAve2, cmap='gray', origin='upper')
x0_2 = 1010       # x-coordinate of bottom-left vertex
y0_2 = 350       # y-coordinate of bottom-left vertex
width_2 = 100    # rectangle width in pixels
height_2 = 50   # rectangle height in pixels
rect = patches.Rectangle(
    (x0_2, y0_2),
    width_2,
    height_2,
    linewidth=2,
    edgecolor='red',
    facecolor='none'
)

ax_ROI2.add_patch(rect)
plt.show()

bkg12 = np.mean(data12["raw"][:, y0_2:y0_2+height_2, x0_2:x0_2+width_2])
print(f"Mean intensity of ROI in M12 = {bkg12:.4f}")

bkg22 = np.mean(data22["raw"][:, y0_2:y0_2+height_2, x0_2:x0_2+width_2])
print(f"Mean intensity of ROI in M22 = {bkg22:.4f}")

bkg32 = np.mean(data32["raw"][:, y0_2:y0_2+height_2, x0_2:x0_2+width_2])
print(f"Mean intensity of ROI in M32 = {bkg32:.4f}")

bkgpol2 = np.mean(data_pol2["raw"][:, y0_2:y0_2+height_2, x0_2:x0_2+width_2])
print(f"Mean intensity of ROI with polariser = {bkgpol2:.4f}")

# NOTE: Values are relatively similar for the three measurements with a waveplate
# and approximately half for the polariser, as expected. The values are also similar for the two different scenes.
# I wouldn't use any correction factor for the background.  

#%% Interferogram analysis
# Compare the average interferograms of 3 states in the same measurement


# No waveplate
    # Referencing the interferogram in Fourier domain 
fig, ax = plt.subplots()
imageAve = np.mean(data3["raw"], axis=0)
image = ax.imshow(imageAve, cmap='gray', origin='upper')
x0 = 250       # x-coordinate of bottom-left vertex
y0 = 800       # y-coordinate of bottom-left vertex
width = 20    # rectangle width in pixels
height = 20   # rectangle height in pixels
rect = patches.Rectangle(
    (x0, y0),
    width,
    height,
    linewidth=2,
    edgecolor='red',
    facecolor='none'
)
ax.add_patch(rect)
plt.show()


# ---- average interferogram over a small ROI ----
roi1 = data3["raw"][:, y0:y0+height, x0:x0+width]   # (n_pos, h_roi, w_roi)
interf1 = roi1.mean(axis=(1, 2))                     # (n_pos,) <- keeps the scan axis
pos1 = np.asarray(data3["pos"], float)               # one value per frame

# plt.figure()
# plt.plot(pos1, interf1)
# plt.xlabel('Wedge position (mm)')        # or 'Delay (fs)' -- whatever pos1 really is
# plt.ylabel('ROI mean intensity')
# plt.title('Interferogram')
# plt.show()
#%%


idx = barycenter_index(interf1)
print(f"[Measurement PP] ZPD centre (barycenter): {pos1[idx]:.4f} mm")
pos1_centered = pos1 - pos1[idx]  # shift the wedge positions so that ZPD is at 0

baseline = np.mean(interf1)  # or use a low-pass filter if the baseline is not constant
sig1 = interf1 - baseline
idx_zpd = barycenter_index(sig1)
half_width = min(idx_zpd, len(sig1) - 1 - idx_zpd)

# Create a symmetric Hamming window
window = np.hamming(2 * half_width + 1)

# Apply the window
sig1_apod = np.zeros_like(sig1, dtype=float)

sig1_apod[idx_zpd - half_width : idx_zpd + half_width + 1] = (
    sig1[idx_zpd - half_width : idx_zpd + half_width + 1] * window
)
sig1 = sig1 * np.hamming(len(sig1))  # optional apodization to reduce spectral leakage
plt.figure()
plt.plot(pos1, interf1)
plt.xlabel('Wedge position (mm)')        # or 'Delay (fs)' -- whatever pos1 really is
plt.ylabel('ROI mean intensity')
plt.title('Interferogram no baseline')
plt.show()
pseudo = 1000*np.linspace(-0.2, 0.2, 10000)# pseudo-wavelengths in microns
spec1 = FourierDir(pos1_centered, sig1, pseudo)  # complex, same nu grid as the cube code
amp1 = np.abs(spec1)

# plt.figure()
# plt.plot(pseudo, amp1)
# plt.xlabel('Pseudofrequency (1/mm)')        # or 'Delay (fs)' -- whatever pos1 really is
# plt.ylabel('|FT| (a.u.)')
# plt.title('ROI spectrum')
# plt.show()

# --- Average interferogram over a small ROI for the reference 
roi1pol = data_pol["raw"][:, y0:y0+height, x0:x0+width]   # (n_pos, h_roi, w_roi)
interf1pol = roi1pol.mean(axis=(1, 2))                     # (n_pos,) <- keeps the scan axis
pospol = np.asarray(data_pol["pos"], float)  
pospol_centered = pospol - pospol[barycenter_index(interf1pol)]  # shift the wedge positions so that ZPD is at 0

baselinepol = np.mean(interf1pol)  # or use a low-pass filter if the baseline is not constant
sig1pol = interf1pol - baselinepol
sig1pol = sig1pol * np.hamming(len(sig1pol)) 

fig, axInt = plt.subplots()
axInt.plot(pos1_centered, interf1, label="Data")
axInt.plot(pospol_centered, interf1pol, label="Reference")
axInt.legend()

specpol = FourierDir(pospol_centered, sig1pol, pseudo)  # complex, same nu grid as the cube code
amppol = np.abs(specpol)
phasepol = np.angle(specpol)

fig, axSpec = plt.subplots()
axSpec.plot(pseudo, amp1, label = 'Data')
axSpec.plot(pseudo, amppol, label = 'Reference')
axSpec.set_xlabel('Pseudofrequency (1/mm)')        # or 'Delay (fs)' -- whatever pos1 really is
axSpec.set_ylabel('|FT| (a.u.)')
axSpec.set_title('ROI spectrum')
axSpec.legend()
plt.show()
#%%
    # phasing the interferogram
spec1phased = spec1 * np.exp(-1j * phasepol)  

interf1phased = (FourierInv(pseudo, spec1phased, pos1_centered))  # back to the original wedge positions
fig, axInt = plt.subplots()
axInt.plot(pos1_centered, interf1-np.mean(interf1), label="Raw interferogram")
axInt.plot(pos1_centered, interf1phased-np.mean(interf1phased), label="Phased interferogram")
axInt.plot(pospol_centered, interf1pol-np.mean(interf1pol), label="Reference interferogram")
axInt.set_xlabel('Wedge position (mm)')    
axInt.set_xlim(-0.05, 0.05)    
axInt.legend()
#%%
# supersampling 
pos_supersampled = np.linspace(pos1_centered.min(), pos1_centered.max(), 500)
interf1_phased_supersampled = FourierInv(pseudo, spec1phased, pos_supersampled)
interfpol_supersampled = FourierInv(pseudo, specpol, pos_supersampled)
fig, axInt = plt.subplots()
axInt.plot(pos_supersampled, interf1_phased_supersampled, label="Phased interferogram")
axInt.plot(pos_supersampled, interfpol_supersampled, label="Reference interferogram")
axInt.set_xlabel('Wedge position (mm)')    
axInt.set_xlim(-0.05, 0.05)    
axInt.legend()

#%% Plotting spectra of imported npz files
S, lam = _load_cube(r"C:\Users\marti\Desktop\Lab_temp\CUNY\empire\20260709_152257.empire_10cm_posz2_320_V.npz")
wvl_idx = 310
frame_lam = S[wvl_idx, :, :]  # first wavelength frame
plt.imshow(frame_lam, cmap='hot', vmin=0, vmax=np.max(frame_lam))
plt.colorbar(label='Intensity')
plt.show()


#%% 
# Simulated interferograms for Stokes 
import numpy as np
import matplotlib.pyplot as plt

# ---------------- parameters ----------------
period   = 1.0                # fringe period (arbitrary delay units)
n_per    = 1.6                # half-range of the delay axis, in fringe periods
sigma    = 2.5 * period       # width of the Gaussian coherence envelope
delay    = np.linspace(-n_per * period, n_per * period, 2000)

# ---------------- interferograms ----------------
envelope = np.exp(-(delay / sigma) ** 2)
phase    = 2 * np.pi * delay / period

I_lcp   =  envelope * np.cos(phase)     # LCP: maximum at zero delay
I_rcp   = -envelope * np.cos(phase)     # RCP: opposite handedness -> pi phase shift
I_unpol =  np.zeros_like(delay)         # unpolarized: the two cancel, no modulation

# ---------------- plot ----------------
plt.rcParams.update({"font.size": 16, "font.family": "DejaVu Sans"})

fig, ax = plt.subplots(figsize=(6, 3.3))

ax.plot(delay, I_lcp,   color="blue",  lw=1.5)
ax.plot(delay, I_rcp,   color="red",   lw=1.5)
ax.plot(delay, I_unpol, color="black", lw=1.5)

# dashed line at zero delay, from the RCP minimum to the LCP maximum
ax.plot([0, 0], [I_rcp.min(), I_lcp.max()], "k--", lw=1)

# axes styling: inward ticks, no tick labels
ax.set_xlabel("Delay", fontsize=20)
ax.set_ylabel("Amplitude", fontsize=20)
ax.set_ylim(-1.1, 1.1)
ax.set_yticks([-0.5, 0, 0.5, 1.0])
ax.tick_params(direction="in", length=4, top=False, right=False,
               labelbottom=False, labelleft=False)
ax.tick_params(which="minor", length=0)

# legend above the plot, in one row, no frame
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
          frameon=False, fontsize=16, handlelength=2.2, columnspacing=2.5)

plt.tight_layout()
plt.show()


fig, ax = plt.subplots(figsize=(6, 3.3))
ax.plot(delay, I_unpol, color="black", lw=1.5)

# dashed line at zero delay, from the RCP minimum to the LCP maximum
ax.plot([0, 0], [I_rcp.min(), I_lcp.max()], "k--", lw=1)

# axes styling: inward ticks, no tick labels
ax.set_xlabel("Delay", fontsize=20)
ax.set_ylabel("Amplitude", fontsize=20)
ax.set_ylim(-1.1, 1.1)
ax.set_yticks([-0.5, 0, 0.5, 1.0])
ax.tick_params(direction="in", length=4, top=False, right=False,
               labelbottom=False, labelleft=False)
ax.tick_params(which="minor", length=0)

# legend above the plot, in one row, no frame
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
          frameon=False, fontsize=16, handlelength=2.2, columnspacing=2.5)

plt.tight_layout()
plt.show()



I_lcp   =  envelope * np.cos(phase+np.pi/2)     # LCP: maximum at zero delay
I_rcp   = envelope * np.cos(phase-np.pi/2)     # RCP: opposite handedness -> pi phase shift
fig, ax = plt.subplots(figsize=(6, 3.3))

ax.plot(delay, I_lcp,   color="black",  lw=1.5)
ax.plot(delay, I_rcp,   color="black",  lw=1.5, linestyle="--")
ax.plot(delay, I_unpol, color="black", lw=1.5)

# dashed line at zero delay, from the RCP minimum to the LCP maximum
ax.plot([0, 0], [I_rcp.min(), I_lcp.max()], "k--", lw=1)

# axes styling: inward ticks, no tick labels
ax.set_xlabel("Delay", fontsize=20)
ax.set_ylabel("Amplitude", fontsize=20)
ax.set_ylim(-1.1, 1.1)
ax.set_yticks([-0.5, 0, 0.5, 1.0])
ax.tick_params(direction="in", length=4, top=False, right=False,
               labelbottom=False, labelleft=False)
ax.tick_params(which="minor", length=0)

# legend above the plot, in one row, no frame
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
          frameon=False, fontsize=16, handlelength=2.2, columnspacing=2.5)

plt.tight_layout()
plt.show()


#%% -----------------------------------------------------
# Read csv file with average spectra 

wavelength, spectrum_roi = read_csv_spectra("C:\Users\marti\Desktop\Lab_temp\CUNY\empire\20260709_152257.empire_10cm_posz2_320_V_bkg.csv")
wavenumber = 1e4 / wavelength 
    # Plot the ROI spectrum
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(wavenumber, spectrum_roi, color='blue', linewidth=1.5)
ax.set_xlabel('Wavenumber (cm$^{-1}$)', fontsize=18)
ax.set_ylabel('Intensity (a.u.)', fontsize=18)
ax.yaxis.set_label_position("right")
ax.tick_params(axis='both', labelsize=16, labelright=False, labelleft=False,  direction='in')
ax.grid(False)
ax.tight_layout()
ax.show()

#%%
spec2 = pd.read_csv(r"C:\Users\marti\Desktop\Lab_temp\CUNY\empire\20260709_152821.empire_10cm_posz2_320_V_spectrum_2.csv")
    # Extract the columns
wavelength2 = spec2['wavelength_um']
wavenumber2 = 1e4 / wavelength2
spectrum_roi2 = spec2['ROI1']

    # Plot the ROI spectrum
fig2, ax2 = plt.subplots(figsize=(6, 5))
ax2.plot(wavenumber2, spectrum_roi2, color='blue', linewidth=1.5)
ax2.set_xlabel('Wavenumber (cm$^{-1}$)', fontsize=18)
ax2.set_ylabel('Intensity (a.u.)', fontsize=18)
ax2.yaxis.set_label_position("right")
ax2.tick_params(axis='both', labelsize=16, labelright=False, labelleft=False,  direction='in')
ax2.grid(False)
ax2.tight_layout()
ax2.show()

#%%
  # Plot double axis spectra
fig_Tot, ax_Tot = plt.subplots(figsize=(6, 5))

# First spectrum (left y-axis)
ax_Tot.plot(wavenumber, spectrum_roi, color='red', linewidth=1.5)
ax_Tot.set_xlabel('Wavenumber (cm$^{-1}$)', fontsize=16)
ax_Tot.set_ylabel('Intensity (a.u.)', color='red', fontsize=16)
ax_Tot.tick_params(axis='both', labelsize=14)
ax_Tot.tick_params(axis='y', labelcolor='red')

# Second spectrum (right y-axis)
ax2 = ax_Tot.twinx()
ax2.plot(wavenumber2, spectrum_roi2, color='blue', linewidth=1.5)
ax2.set_ylabel('Intensity (a.u.)', color='blue', fontsize=16)
ax2.tick_params(axis='y', labelsize=14, labelcolor='blue')


# Normalised
fig_Tot, ax_Tot = plt.subplots(figsize=(6, 5))

# First spectrum (left y-axis)
ax_Tot.plot(wavelength, spectrum_roi/np.max(spectrum_roi), color='green', linewidth=2, linestyle='--')
ax_Tot.set_xlabel('Wavelength [nm]', fontsize=20)
ax_Tot.set_ylabel('Intensity [norm.un.]', fontsize=20)
ax_Tot.tick_params(axis='both', labelsize=16)

# Second spectrum (right y-axis)
ax_Tot.plot(wavelength2, spectrum_roi2/np.max(spectrum_roi2), color='blue', linewidth=2)


#%% ------------------------------------------------------
# Read interferograms from single scans 
position, interf = read_csv_interf(r"C:\Users\marti\Desktop\Lab_temp\CUNY\YVO\20261202_ enhanced_res_test\3 slits_new target\3 slits_new target\20261202_123449.tripleslits_newTarget_none_r1.csv")
    # Plot
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(position, interf, color='blue', linewidth=1.5)
ax.set_xlabel('Delay [mm]', fontsize=18)
ax.set_ylabel('Intensity [a.u.]', fontsize=18)
ax.yaxis.set_label_position("right")
ax.tick_params(axis='both', labelsize=16, labelright=False, labelleft=False,  direction='in')
ax.grid(False)

# # Crop position and interferogram consistently
# position_original = np.asarray(position)
# interf_original = np.asarray(interf)

# position = position_original[950:]
# interf = interf_original[950:]

# Interferogram processing
baseline = np.mean(interf)
C = interf - baseline

# Find ZPD
idx_zpd = barycenter_index(C)

half_width = min(idx_zpd, len(C) - 1 - idx_zpd)

# Create a symmetric Hamming window around ZPD
window = np.hamming(2 * half_width + 1)

C_apod = np.zeros_like(C, dtype=float)

C_apod[idx_zpd - half_width : idx_zpd + half_width + 1] = (
    C[idx_zpd - half_width : idx_zpd + half_width + 1] * window
)

# Plot interferogram
fig, ax = plt.subplots(figsize=(6, 5))

ax.plot(position, C, color='blue', linewidth=1.5,
        label='Original')

ax.set_xlabel('Delay', fontsize=20)
ax.set_ylabel('Intensity (a.u.)', fontsize=20)

ax.tick_params(axis='both', labelsize=16, direction='in')
ax.grid(False)

ax2 = ax.twinx()

ax2.plot(position, C_apod, color='red', linewidth=1.5,
         label='Apodized')

ax2.set_ylabel('Apodized intensity (a.u.)', fontsize=20)

plt.show()


# Generate spectrum from the apodized interferogram
pseudo = 1000* np.linspace(0.01, 0.2, 10000)# pseudo-wavelengths in mm
spec = FourierDir(position, C_apod, pseudo)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(pseudo, abs(spec), color='blue', linewidth=1.5,
        label='Spectrum')

ax.set_xlabel('Pseudo-frequency [mm^-1]', fontsize=20)
ax.set_ylabel('Intensity (a.u.)', fontsize=20)

ax.tick_params(axis='both', labelsize=16, direction='in')
ax.grid(False)
#%%
# Read spectral calibration file
fileCal = pd.read_csv(
    r"C:\Users\marti\OneDrive - Politecnico di Milano\MAGISTRALE\Thesis\MatLab\Calibration\Edelweiss - CUNY\Calibration_261129.txt",
    sep='\t',
    header=None
)

# Extract reference data
wavelength_ref = fileCal.iloc[0, :].to_numpy()
pseudofrequency_ref = fileCal.iloc[1, :].to_numpy()

# Sort reference data for interpolation
sort_idx = np.argsort(wavelength_ref)

wavelength_ref = wavelength_ref[sort_idx]
pseudofrequency_ref = pseudofrequency_ref[sort_idx]

# Create interpolation function
interp_func = interp1d(
    pseudofrequency_ref,
    wavelength_ref,
    kind='linear',
    bounds_error=False,
    fill_value='extrapolate'
)

# Interpolate spectral calibration
wave = interp_func(pseudo)

fig, ax = plt.subplots(figsize=(6, 5))

ax.plot(wave, np.abs(spec))

ax.set_xlabel('Wavelength [um]', fontsize=20)
ax.set_ylabel('|FT| (a.u.)', fontsize=20)
ax.set_xlim(0.45, 0.6)

ax.tick_params(axis='both', labelsize=16, direction='in')

plt.show()
#%% Analysis for extended resolution
# Read csv file with temporal trace from lock in 

t, R = read_csv_R(r"C:\Users\marti\Desktop\Lab_temp\CUNY\YVO\20261104_175450.HeNe_scan.monitor_6mm_3.csv")
    # Plot the temporal trace
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(t, R, color='blue', linewidth=1.5)
ax.set_xlabel('Time (s)', fontsize=18)
ax.set_ylabel('Intensity (a.u.)', fontsize=18)
ax.yaxis.set_label_position("right")
ax.tick_params(axis='both', labelsize=16, labelright=False, labelleft=False,  direction='in')
ax.grid(False)
plt.show()

R_ref = R[:250].mean()
R_6mm = R[305:].mean()

R_change = R_6mm - R_ref
print("R_ref in mV:", R_ref*1000)
print("R_change in mV:", R_change*1000)
print(" R change in %:", R_change/R_ref*100)
#%%
t, R = read_csv_R(r"C:\Users\marti\Desktop\Lab_temp\CUNY\YVO\20261104_175215.HeNe_scan.monitor_13mm_3.csv")
    # Plot the temporal trace
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(t, R, color='blue', linewidth=1.5)
ax.set_xlabel('Time (s)', fontsize=18)
ax.set_ylabel('Intensity (a.u.)', fontsize=18)
ax.yaxis.set_label_position("right")
ax.tick_params(axis='both', labelsize=16, labelright=False, labelleft=False,  direction='in')
ax.grid(False)
plt.show()


R_ref = R[:230].mean()
R_13mm = R[260:].mean()

R_change = R_13mm - R_ref
print("R_ref in mV:", R_ref*1000)
print("R_change in mV:", R_change*1000)
print(" R change in %:", R_change/R_ref*100)

#%%
t, R = read_csv_R(r"C:\Users\marti\Desktop\Lab_temp\CUNY\YVO\20261104_175014.HeNe_scan.monitor_19mm_3.csv")
    # Plot the temporal trace
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(t, R, color='blue', linewidth=1.5)
ax.set_xlabel('Time (s)', fontsize=18)
ax.set_ylabel('Intensity (a.u.)', fontsize=18)
ax.yaxis.set_label_position("right")
ax.tick_params(axis='both', labelsize=16, labelright=False, labelleft=False,  direction='in')
ax.grid(False)
plt.show()


R_ref = R[:225].mean()
R_19mm = R[250:].mean()

R_change = R_19mm - R_ref
print("R_ref in mV:", R_ref*1000)
print("R_change in mV:", R_change*1000)
print(" R change in %:", R_change/R_ref*100)
