# MIDIR Lock-in Acquisition (`LIA_mcs2`)

A PyQt6 acquisition application for **step-scan lock-in measurements**: a
**SmarAct MCS2** stage is swept from a start to a stop position in N steps and a
**Stanford Research SR865A** lock-in amplifier is read at every position,
building an intensity trace against stage position. The TWINS wedge sits on the
MCS2 stage, so this sweep is the interferometer scan.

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
    lockin_panel.py         SR865A connection, demodulator settings, reading
    mcs2_panel.py           MCS2 connection, referencing, manual moves
    plate_stages_panel.py   three KDC101 plate motors (per-motor serial)
    lockin_scan_panel.py    scan parameters, dwell time, plate configurations, save
    device_controller.py    runs blocking driver calls on a worker thread
  instruments/
    lockin_sr860.py         SR865A over VXI-11 / VISA / raw TCP / simulate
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
stage is commanded, its arrival is verified against the encoder, and the lock-in
is then read as fast as the link allows for the **dwell time**; the point is the
mean of every reading taken, with its standard error and the read count. X, Y
and R are recorded alongside the chosen channel (free when the channel is one of
them — a single `SNAP?` returns all three), so a scan can be re-phased offline.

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
| SR865A lock-in | VXI-11 over LAN (no runtime needed), VISA (needs NI-VISA or Keysight IO installed system-wide), raw TCP port 23, or simulate |
| MCS2 stage | `smaract.ctl` + SmarActCTL.dll from the MCS2 SDK |
| KDC101 plate motors | pylablib, else Thorlabs Kinesis .NET through pythonnet |

See `requirements.txt` for the install details and the pyvisa warning.
