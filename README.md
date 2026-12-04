# MIDIR Photon-counting Acquisition (`HH400_mcs2`)

A PyQt6 acquisition application for **step-scan photon-counting measurements**:
a **SmarAct MCS2** stage is swept from a start to a stop position in N steps and
an **APD on a PicoQuant HydraHarp 400** is read at every position, building an
intensity trace against stage position. The TWINS wedge sits on the MCS2 stage,
so this sweep is the interferometer scan.

This branch is `LIA_mcs2` with the detector swapped: the SR865A lock-in is
replaced by the counter and **nothing else changes** -- same stage, same plate
motors, same scan panel, same saved files. The lock-in driver and panel are
still in the tree, unused, so the two branches stay easy to merge.

Three identical **Thorlabs MTS50-Z8** plate motors (KDC101 controllers) can
insert optics into the beam, and the whole sweep can be repeated once per
plate configuration.

> This branch is the lock-in rig only — there is **no camera**. The
> hyperspectral camera app (`main.py`, `camera/`, `ui/main_window.py`, the
> Thorlabs delay stage and the rotation mount) lives on the `main` branch.

## Run

```
run_lockin.bat                         # or: python main_lockin.py
python main_lockin.py --simulate       # whole scan path, nothing plugged in
```

Every driver has a simulate mode, so the app runs with no hardware and no
instrument packages installed.

## Layout

```
  main_lockin.py          entry point  (--simulate)
  ui/
    lockin_window.py        orchestrator: tabs, scan trace, live monitor, saving
    hh400_panel.py          HydraHarp connection, CFD + gate settings, reading
    lockin_panel.py         SR865A panel -- UNUSED on this branch
    mcs2_panel.py           MCS2 connection, referencing, manual moves
    plate_stages_panel.py   three KDC101 plate motors (per-motor serial)
    lockin_scan_panel.py    scan parameters, dwell time, plate configurations, save
    device_controller.py    runs blocking driver calls on a worker thread
  instruments/
    hydraharp_hh400.py      HydraHarp 400 through hhlib64.dll, or simulate
    lockin_sr860.py         SR865A driver -- UNUSED on this branch
    lockin_scan.py          the step-scan engine (move, dwell, average, record)
    mcs2_stage.py           SmarAct MCS2 (smaract.ctl, picometre units)
    kinesis_stage.py        Thorlabs KDC101 plate motor, millimetre interface
    spectrum_processor.py   1-D interferogram -> spectrum (DFT)
    srsinst.sr860/          vendored copy of the lock-in driver (fallback only;
                            the pip-installed package always takes precedence)
  Twins/ASRC calibration/   parameters_{cal,int}.txt  spectral + motor calibration
  docs/LOCKIN_APP.md        how the app is put together
```

### Also here: offline analysis of saved hyperspectral data

These read `.npz` cubes acquired with the camera app. They are unrelated to
the lock-in measurement and need `scipy` / `pandas` / `Pillow`:

```
  analysis_app.py         Z-series hyperspectral analyzer     (analyze.bat)
  view_hyperspectral.py   standalone cube viewer              (view.bat)
  recover_fft.py          finish an interrupted K-space acquisition
  ui/measure_kspace.py    HyperViewer + .npz loading (the viewer imports it)
  instruments/            analysis.py calibration.py dsp.py hyperspectral.py
                          rgb_response.py walkoff.py subtwinslv.py twins_stage.py
  docs/CONTINUUM_SUBTRACTION.md
```

## Measurement

**One sweep.** Start, Stop and Steps set the MCS2 geometry. At each position the
stage is commanded, its arrival is verified against the encoder, and the counter
is then read repeatedly for the **dwell time**; the point is the mean of every
reading taken, with its standard error and the read count. One reading takes one
**gate**, so `dwell / gate` is how many readings go into a point -- the Scan tab
says so under the dwell box.

**What is recorded** (Counter tab, "Record"):

| Channel | Unit | How |
| --- | --- | --- |
| `Count rate` | cps | the hardware rate meter, averaged over the gate. Gated at 100 ms in the device, so a reading never takes less than that. The default. |
| `Counts` | counts | photons inside a gate of exactly the chosen length, from a T2 acquisition. Error bar is sqrt(N). |
| `Sync rate` | cps | the sync input meter, for diagnostics |

No sync signal is needed: the device runs in T2 mode, which time-tags every
event on its own. Histogram (TCSPC) mode is not used -- there is nothing to
histogram when the APD watches a continuous beam.

**Plate configurations.** Each plate has an **Out** position (optic clear of the
beam) and an **In** position (z1, z2, z3), defined once and remembered. Ticking
`Repeat the scan at these configurations` runs the sweep once per ticked
configuration — `none`, `P1`, `P2`, `P3`, `P1+P3`, `P2+P3`, `P1+P2+P3` — driving
all three plates to their targets and waiting for them to arrive before each
sweep. Each configuration is saved as it finishes (`_c1`, `_c2`, …), so an
aborted run keeps everything acquired up to that point.

## Output

`<stamp>.<name>[_c<k>].csv` / `.npz` / `.json` in the save folder:

- **csv** — `position_mm, target_mm, value, error, reads, time_s[, x, y, r]`
- **npz** — the same arrays plus the metadata as JSON
- **json** — metadata only: scan geometry, dwell, time constant and sensitivity,
  the instrument identification strings, and, for a configuration run, the plate
  names, serials, In/Out mask, commanded targets and the positions actually
  measured

## Hardware links

| Instrument | How it is reached |
| --- | --- |
| HydraHarp 400 | USB, through `hhlib64.dll` (HHLib v3.0, from the HydraHarp software or UniHarp). 64-bit Python only. Searched for on PATH and under `C:\Program Files[ (x86)]\PicoQuant\*`; set `HHLIB_PATH` to its folder if it lives anywhere else. Or simulate |
| SR865A lock-in | not used on this branch; see `LIA_mcs2` |
| MCS2 stage | `smaract.ctl` + SmarActCTL.dll from the MCS2 SDK |
| KDC101 plate motors | pylablib, else Thorlabs Kinesis .NET through pythonnet |

See `requirements.txt` for the install details and the pyvisa warning.
