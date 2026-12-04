# MIDIR Photon-counting Acquisition (`HH400_mcs2`)

A PyQt6 acquisition application for **step-scan photon-counting measurements**:
a **SmarAct MCS2** stage is swept from a start to a stop position in N steps and
an **APD on a PicoQuant HydraHarp 400** is read at every position, building an
intensity trace against stage position. The TWINS wedge sits on the MCS2 stage,
so this sweep is the interferometer scan.

Three identical **Thorlabs MTS50-Z8** plate motors (KDC101 controllers) can
insert optics into the beam, and the whole sweep can be repeated once per
plate configuration.

> This branch is the counter rig only — there is **no camera**. The
> hyperspectral camera app (`main.py`, `camera/`, `ui/main_window.py`, the
> Thorlabs delay stage and the rotation mount) lives on the `main` branch.
>
> This branch started as `LIA_mcs2`, which does the same measurement with an
> **SR865A lock-in** instead of a counter. The lock-in driver, its panel and
> the vendored `srsinst.sr860` package have been **removed here** — see
> *Relationship to `LIA_mcs2`* at the end.

## Run

```
run_counter.bat                        # or: python main_counter.py
python main_counter.py --simulate      # whole scan path, nothing plugged in
```

Every driver has a simulate mode, so the app runs with no hardware and no
instrument packages installed. The simulator produces fringes under a Gaussian
envelope with shot noise, driven by the real scan geometry, so the whole path
from stage geometry to saved file can be exercised offline.

## Layout

```
  main_counter.py         entry point  (--simulate)
  ui/
    counter_window.py       orchestrator: tabs, scan trace, live monitor, saving
    hh400_panel.py          HydraHarp connection, CFD + gate settings, reading
    mcs2_panel.py           MCS2 connection, referencing, manual moves
    plate_stages_panel.py   three KDC101 plate motors (per-motor serial)
    scan_panel.py           scan parameters, dwell time, plate configurations, save
    device_controller.py    runs blocking driver calls on a worker thread
  instruments/
    hydraharp_hh400.py      HydraHarp 400 through hhlib64.dll, or simulate
    step_scan.py            the step-scan engine (move, dwell, average, record)
    mcs2_stage.py           SmarAct MCS2 (smaract.ctl, picometre units)
    kinesis_stage.py        Thorlabs KDC101 plate motor, millimetre interface
    spectrum_processor.py   1-D interferogram -> spectrum (DFT)
  Twins/ASRC calibration/   parameters_{cal,int}.txt  spectral + motor calibration
  docs/LOCKIN_APP.md        the SR865A-era walkthrough; accurate for `LIA_mcs2`,
                            not for this branch (kept for reference)
```

### Also here: offline analysis of saved hyperspectral data

These read `.npz` cubes acquired with the camera app. They are unrelated to
the counter measurement and need `scipy` / `pandas` / `Pillow`:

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
reading taken, with the spread of those readings and the read count. One reading
takes one **gate**, so `dwell / gate` is how many readings go into a point — the
Scan tab says so under the dwell box.

**What is recorded** (Counter tab, "Record"):

| Channel | Unit | How |
| --- | --- | --- |
| `Count rate` | cps | the hardware rate meter, averaged over the gate. The meter is gated at 100 ms inside the device, so a reading never takes less than that and a gate below 100 ms buys nothing here. The default. |
| `Counts` | counts | photons inside a gate of exactly the chosen length, counted from a T2 acquisition. The window is hardware-timed; the shot-noise error on one reading is sqrt(N). |
| `Sync rate` | cps | the sync input meter, for diagnostics |

No sync signal is needed: the device runs in T2 mode, which time-tags every
event on its own. Histogram (TCSPC) mode is not used — there is nothing to
histogram when the APD watches a continuous beam.

**Plate configurations.** Each plate has an **Out** position (optic clear of the
beam) and an **In** position (z1, z2, z3), defined once and remembered. Ticking
`Repeat the scan at these configurations` runs the sweep once per ticked
configuration — `none`, `P1`, `P2`, `P3`, `P1+P3`, `P2+P3`, `P1+P2+P3` — driving
all three plates to their targets and waiting for them to arrive before each
sweep. Each configuration is saved as it finishes (`_c1`, `_c2`, …), so an
aborted run keeps everything acquired up to that point.

---

# How it works, step by step

Three layers, and the middle one is why swapping the detector was a small change:

| Layer | File | Knows about |
| --- | --- | --- |
| Driver | `instruments/hydraharp_hh400.py` | HHLib, ctypes, T2 records. Nothing about Qt. |
| Engine | `instruments/step_scan.py` | stage + "a detector". Nothing about HydraHarps or Qt. |
| GUI | `ui/hh400_panel.py`, `ui/scan_panel.py`, `ui/counter_window.py` | widgets, threads, files |

The engine only ever calls `read_channel(name)`, `time_constant`,
`filter_slope` and `settings_snapshot()` on whatever detector object it was
handed. The SR865A driver on `LIA_mcs2` answers the same four, which is what
keeps the two branches' scan code nearly identical.

## 1. Loading the DLL

`hhlib64.dll` is a C library, not a Python package. `_hhlib()` walks the
candidate list from `dll_candidates()` — `$HHLIB_PATH`, then the bare name
(PATH + System32), then globs over `C:\Program Files[ (x86)]\PicoQuant\*` —
and loads the first one that works, after putting its folder on the DLL search
path with `os.add_dll_directory`. That last part matters: since Python 3.8 the
folder of the DLL being loaded is no longer searched for *its* dependencies, so
a complete installation can otherwise fail to load with a message naming
nothing in particular.

`_declare(lib)` then sets `argtypes` and `restype` on all 25 functions used.
This is not cosmetic. Without it ctypes guesses the C prototype from whatever
Python objects are passed, and the guess is wrong for pointers on 64-bit
Windows: `HH_GetBaseResolution` wants to write 8 bytes through a `double*`, and
handed a 32-bit int it corrupts the stack instead of returning a number.
Declaring the types also makes an arity mistake a clean Python error rather
than a crash.

Every HHLib function returns `int`: `0` is success, negative is an error code.
`_check()` turns a negative into `HH_GetErrorString`'s own text wrapped in a
`HydraHarpError`, so what appears in the status bar is PicoQuant's wording.

**Find devices** (`find_devices()`) loops `HH_OpenDevice` + `HH_CloseDevice`
over indices 0–7. There is no "list devices" call in the API — opening *is* the
enumeration, and a device another program holds simply fails to open and does
not appear.

## 2. Connect

`HH400Panel._toggle_connect()` reads the widgets **on the GUI thread**, copies
them onto the driver, and hands a closure to `DeviceController.run()`, which
runs it on a worker thread — the sequence below takes several seconds and would
otherwise freeze the window.

`HydraHarpHH400._open()`, in order:

1. `HH_GetLibraryVersion`, compared against `"3.0"`. A mismatch is reported but
   **not** fatal: all of 3.0.0.x share this API.
2. `HH_OpenDevice` on the index given, or all 8 if the address is blank. If a
   serial number was typed instead, each device is opened, its serial compared,
   and closed again if it is not the one asked for.
3. `HH_Initialize(dev, MODE_T2, 0)` — **T2 mode, internal clock** (see §4).
4. `HH_GetHardwareInfo`, `HH_GetNumOfInputChannels`, `HH_GetBaseResolution` —
   model string, how many inputs exist, hardware bin width in ps.
5. `HH_Calibrate` — a few seconds. The manual asks for it after warm-up, and
   connect is the one moment it is never in the way.
6. `apply_settings()` (§3).

If any step raises, `connect()` catches it, puts the text in `last_error` and
calls `_safe_close()`, so a failed connection never leaves the device open and
retrying is clean.

## 3. Apply settings

`apply_settings()` writes five things:

- `HH_SetSyncDiv(dev, 1)` — **always 1 here.** The divider discards sync events,
  which makes sense when a laser's 80 MHz sync would swamp the meter; in T2 mode
  sync pulses are data like any other event, so dividing them discards data.
- `HH_SetSyncCFD`, `HH_SetSyncChannelOffset` — the sync input, configured for
  completeness even though nothing is plugged into it.
- Per input channel: `HH_SetInputCFD(dev, ch, level, zerocross)` and
  `HH_SetInputChannelOffset(dev, ch, offset)`.

The CFD level is the one setting with real physics in it: the discriminator
threshold must sit above the amplifier noise and below the APD pulse height.
Too low counts noise (a suspiciously high dark rate), too high loses photons (a
rate still linear in light, but with the wrong slope). 50 mV / 10 mV are
PicoQuant's defaults — a starting point for a threshold scan, not a calibration.

Settings go to **all** channels, not just the one in use: a few extra calls, and
moving the APD to another socket then needs no reconfiguration.

Finally `_fresh_after = now + 0.4 s`, because writing the divider invalidates
the rate meters for 400 ms (§4).

## 4. The two ways to read, and why T2

TCSPC is off the table: histogram mode bins arrival times *relative to a sync
pulse*, and there is no sync. T2 mode time-tags each event independently with
no reference needed, so it degenerates neatly into a plain event counter. That
is the whole reason for `MODE_T2`.

### `Count rate` — the hardware meter

`count_rate()` is one `HH_GetCountRate` call. But the meter inside the device is
**gated at 100 ms**: read it twice in 10 ms and the identical number comes back
twice. Averaging repeats of that would look like a beautifully quiet detector
and mean nothing, so `_wait_for_fresh_meter()` holds until a full gate has
passed since the previous read.

`averaged_rate()` is what the scan actually calls: `n = ceil(gate_s / 0.1)`
fresh meter reads, averaged. A 0.1 s gate is one meter read; 1.0 s is ten.

`_wait_settled()` enforces the other wait: for 400 ms after `Initialize` or
`SetSyncDiv` the meters do not read true, and a T2 acquisition started inside
that window counts into a device that is still coming up. Both happen on connect
and on Apply, so without it the first point of a scan started immediately
afterwards reads low. The visible cost is ~0.4 s before the first number after
Connect or Apply — that is the device settling, not the app hanging.

### `Counts` — a real gated acquisition

`gated_counts()`:

1. `HH_StartMeas(dev, tacq_ms)` — the device's own acquisition timer, so the
   window length is hardware-timed, not Python-timed.
2. Loop: `HH_GetFlags` → if `FIFOFULL`, raise. Then `HH_ReadFiFo` into a
   131072-word buffer. If records came back, count them and loop again at once;
   if zero came back, ask `HH_CTCStatus` whether the timer has expired and break
   if so.
3. `finally: HH_StopMeas` — unconditionally, even on an exception, so a failed
   read cannot leave the device acquiring.

The FIFO check matters: at APD rates the on-board FIFO fills in well under a
second, and an overrun **silently drops events**. Returning a number that is
quietly too small is the worst possible failure for a measurement, so it raises
and says to use `Count rate` instead.

Counting is bit arithmetic on the raw records, in `_count_t2_channel()`. The T2
v2 record is 32 bits:

```
bit 31      special
bits 30-25  channel
bits 24-0   time tag
```

A photon is `special == 0`, and then the channel field is the 0-based input
number. `special == 1` marks an overflow (channel `0x3F`), a marker (1–15) or a
sync event (0) — none of which is a photon. So the test is

```python
((words >> 31) == 0) & (((words >> 25) & 0x3F) == channel)
```

evaluated by numpy over the whole buffer at once. The time tags are read and
thrown away: the measurement only needs how many. The recorded number is
therefore a count of individual photon records, with the device's own clock
defining the window.

## 5. One scan point

`StepScanner._dwell_and_read()`:

```
deadline = now + dwell_s
loop:  vals.append(detector.read_channel(parameter))
       if now >= deadline: break
```

The deadline is checked **after** a read, so there is always at least one, and a
point can overrun the dwell by up to one gate — a half-finished integration is
not a reading. `mean` becomes the point, the sample standard deviation (n−1)
becomes `error`, and `len(vals)` becomes `reads`.

So the saved `error` column is **the spread of the readings taken within the
dwell**, not sqrt(N); for a single-read point it is `0.0`. On a `Counts` scan the
Poisson error is sqrt(value) and can be computed from the value column —
comparing the two is a decent check that nothing else is drifting.

`dwell_warning()` flags any dwell shorter than 5 gates, because one or two
readings cannot support an error bar. The Scan tab shows the same arithmetic
live as "N readings of X s per point".

## 6. One sweep

`StepScanner.scan()`, per position:

1. `np.linspace(start, stop, n)` gives all the targets up front.
2. `stage.move_to(target)`, then `stage.wait_for_stop()` — a hardware handshake,
   not a sleep.
3. `positions[i] = stage.get_position()` — **the encoder read-back, not the
   target.** Both are saved.
4. **The arrival check.** MCS2's `Move` is documented not to report an error
   when it cannot execute the movement (wrong channel index, no positioner
   attached, past a range limit): it silently does nothing, `wait_for_stop`
   returns at once, and the position never changes. Without this check a scan
   would complete looking perfectly healthy with every point mislabelled. The
   tolerance is `max(2 µm, 0.2 × step)`, and a failure aborts the scan with a
   message naming the likely causes.
5. Read for the dwell (§5); store mean, spread, read count and timestamp.
6. `n_taken` is incremented **after** those writes, so the GUI thread calling
   `live_trace()` can never see a half-written point. That is the whole locking
   strategy for the live plot: preallocated buffers, one writer, and the counter
   published last.

A detector read that raises aborts the sweep but keeps the points already taken
— every result array is sliced to `taken`.

The metadata is assembled *before* the sweep, from the live instrument,
including `detector.settings_snapshot()` flattened under `detector_*` keys, so
the file describes the hardware as it actually was rather than as the GUI last
remembered it.

## 7. The run, the threads, the files

`ScanPanel._start_scan()` validates everything up front — stage and counter
connected, no zero-length range, plate targets inside travel, motors online —
because discovering a bad plate target halfway through a seven-configuration run
wastes everything acquired after it. It then reads every widget value it will
need, and only then starts a `threading.Thread`.

The loop nesting is plate configurations outside, stage ranges inside: moving
the plates is the slow part, so all ranges are swept while they stay put. With
more than one sweep and autosave on, **each sweep is written the moment it
finishes**, so aborting keeps what is already acquired.

Thread discipline, which is what keeps this from being flaky:

- The worker never touches a widget. It communicates by Qt signals
  (`sig_progress`, `sig_status`, `sig_scan_done`), which Qt delivers on the GUI
  thread.
- The device is touched from one thread at a time: `HH400Panel.freeze(True)`
  disables the counter panel and stops the 5 Hz monitor for the duration of a
  scan, so the scan thread has HHLib to itself. An `RLock` inside the driver
  guards each call sequence as well.
- The live monitor polls with `count_rate(fresh=False)` — whatever the meter
  currently holds, no waiting — because the GUI thread must never block for a
  gate. The timer is slower than 100 ms, so consecutive ticks still see new
  values.
- With **Counts** selected, the strip chart plots `rate × gate`, an *estimate*:
  the monitor never runs a gated acquisition. The scan does.

## Output

`<stamp>.<name>[_c<k>][_r<j>].csv` / `.npz` / `.json` in the save folder:

- **csv** — `position_mm, target_mm, value, error, reads, time_s, r`
- **npz** — the same arrays plus the metadata as JSON
- **json** — metadata only: scan geometry, dwell, integration time, every
  counter setting under `detector_*` (including HHLib's own warnings as read at
  the start of the sweep), the instrument identification strings, and, for a
  configuration run, the plate names, serials, In/Out mask, commanded targets
  and the positions actually measured

`r` is a verbatim copy of `value`. The offline analysis in `PhD/Python/CUNY`
reads the `r` column of every scan this app writes (`read_csv_lia`), and a
counter has no quadrature to put there, so the magnitude is written under both
names and those scripts work unchanged on counter data.

## Hardware links

| Instrument | How it is reached |
| --- | --- |
| HydraHarp 400 | USB, through `hhlib64.dll` (HHLib v3.0, from the HydraHarp software or UniHarp). 64-bit Python only. Searched for on PATH and under `C:\Program Files[ (x86)]\PicoQuant\*`; set `HHLIB_PATH` to its folder if it lives anywhere else. Or simulate |
| MCS2 stage | `smaract.ctl` + SmarActCTL.dll from the MCS2 SDK |
| KDC101 plate motors | pylablib, else Thorlabs Kinesis .NET through pythonnet |

See `requirements.txt` for the install details.

## If something goes wrong

| Symptom | Cause |
| --- | --- |
| `hhlib64.dll not found` | The DLL is somewhere the search does not cover: set `HHLIB_PATH` to its folder. The full list of paths tried is printed to the console. |
| `[WinError 193] %1 is not a valid Win32 application` | 32-bit Python against the 64-bit DLL (or the reverse). |
| `Could not find module '...\hhlib64.dll' (or one of its dependencies)` **with the full path shown** | The DLL is there but something it links against is not — the HydraHarp driver/runtime may not be installed on that machine. |
| `no HydraHarp found` | USB or power, or another program holds the device. Close the HydraHarp software. This message also means HHLib itself loaded fine. |
| HHLib reports a version other than 3.0 | Reported in the status line, not fatal. If a *major* version differs, the call signatures have moved and the driver needs checking against the new API. |
| `FIFO overrun` on `Counts` | A real rate limit on event-by-event readout, not a bug. Attenuate, shorten the gate, or record `Count rate`. |
| `stage did not reach ... mm` | The arrival check (§6) fired: channel index, positioner not connected, `Find reference` not run, or a range limit. |
| Counts far too high with the light blocked | CFD level below the amplifier noise. |
| Input channel reads nothing | Channels are 0-based as in the API: the socket labelled **1** is channel **0**. |

## Relationship to `LIA_mcs2`

`LIA_mcs2` runs the same measurement with an SR865A lock-in. This branch
replaced the detector and then deleted what the counter does not use:

- removed: `ui/lockin_panel.py`, `instruments/lockin_sr860.py`, the vendored
  `instruments/srsinst.sr860` package, the `srsinst.sr860` requirement, and the
  X/Y/R quadrature path through the scan engine, panel and saved files
- renamed: `main_lockin.py` → `main_counter.py`, `run_lockin.bat` →
  `run_counter.bat`, `ui/lockin_window.py` → `ui/counter_window.py`,
  `ui/lockin_scan_panel.py` → `ui/scan_panel.py`,
  `instruments/lockin_scan.py` → `instruments/step_scan.py`,
  `LockInScanner` → `StepScanner`

The QSettings group names are deliberately **unchanged** (`MIR_CAMERA/LockInScan`
and friends): they are the keys the plate In/Out positions, ranges, dwell and
save folder are already stored under on the lab PC, and renaming them would
silently reset a configured bench to defaults.
