"""Measure tab -- extended-resolution TWINS scans in Thorlabs-motor configurations.

The TWINS (SmarAct) wedge is scanned several times, each time with a different
set of optics inserted in the beam by three Thorlabs MTS50-Z8 motors (one
optic per motor). Every motor has two positions, defined ONCE and remembered:

    Out  -> the motor's optic is clear of the beam (nothing in the interferometer)
    In   -> the optic is in the beam (the fixed position z1 / z2 / z3)

A measurement is **one or more wedge ranges x one or more configurations**,
laid out as in the lock-in app's Scan tab (main_lockin, ui/lockin_scan_panel.py):

- a *range* is a Start/Stop/Steps sweep of the wedge. Add more than one
  ("+ Add range") to cover separate intervals (-5 .. -3 mm and 10 .. 12 mm,
  say) without re-running the panel by hand.
- a *configuration* is a set of motors In. The seven below are acquired in
  order; before each one the three motors are driven to their Out/In targets.

Configurations are the outer loop and ranges the inner one, because moving
the motors is the slow part: every range is swept while the optics stay put.
Every (configuration, range) sweep stores the full ROI frame at every wedge
step and is saved to its own .npz (raw interferogram cube + measured wedge
positions + motor positions) as soon as it finishes, so an aborted run keeps
everything acquired so far. No spectrum is computed here: the
per-configuration interferograms are combined offline.

The files carry the same plate tag as the lock-in app (`..._none`,
`..._6mm`, ..., `..._6_13_19mm`) and, when there is more than one range, the
same `_r1`, `_r2`, ... suffix, so the runs of the two apps line up sweep by
sweep:

    20261119_142530.extended_6_19mm_r2.npz

    1  none       all three motors Out
    2  M1         motor 1 at z1
    3  M2         motor 2 at z2
    4  M3         motor 3 at z3
    5  M1 + M3    motors 1 and 3 at z1, z3
    6  M2 + M3    motors 2 and 3 at z2, z3
    7  M1+M2+M3   all three at z1, z2, z3
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime

import numpy as np
from PyQt6 import QtCore
from PyQt6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton,
    QSpinBox, QVBoxLayout, QWidget,
)

from instruments.subtwinslv import TwinsScanner
from instruments.hyperspectral import DEFAULT_START_MM, DEFAULT_STOP_MM, DEFAULT_N_STEPS
from instruments.twins_stage import TRAVEL_MIN_MM, TRAVEL_MAX_MM
from ui.measure_hyperspectral import (
    LiveInterferogram, _free_gb, LOW_DISK_WARN_GB, LOW_DISK_ABORT_GB,
)

# The configurations, in acquisition order: (label, which motors are IN,
# filename tag). Same set, order and tags as PLATE_CONFIGURATIONS of the
# lock-in app: the tag names the plate thicknesses standing in the beam
# (motor 1 = 6 mm, motor 2 = 13 mm, motor 3 = 19 mm), so a filename says what
# produced it without a lookup table.
CONFIGURATIONS = [
    ("none  (all motors out)", (False, False, False), "none"),
    ("M1  (z1, 6 mm)", (True, False, False), "6mm"),
    ("M2  (z2, 13 mm)", (False, True, False), "13mm"),
    ("M3  (z3, 19 mm)", (False, False, True), "19mm"),
    ("M1 + M3  (z1, z3; 6 + 19 mm)", (True, False, True), "6_19mm"),
    ("M2 + M3  (z2, z3; 13 + 19 mm)", (False, True, True), "13_19mm"),
    ("M1 + M2 + M3  (z1, z2, z3; 6 + 13 + 19 mm)", (True, True, True), "6_13_19mm"),
]
N_MOTORS = 3

#: Wedge ranges one measurement may hold. A cap only so the panel cannot be
#: grown past the point where it still fits on screen (as in the lock-in app).
MAX_RANGES = 8

# A motor counts as "arrived" when it reports no motion and sits within this
# distance of its target; the three motors move simultaneously.
MOTOR_SETTLE_TOL_MM = 0.002
MOTOR_MOVE_TIMEOUT_S = 90.0


class MeasurePanel(QWidget):
    sig_status = QtCore.pyqtSignal(str)
    sig_done = QtCore.pyqtSignal(object)                 # list of per-sweep results
    sig_point = QtCore.pyqtSignal(float, float, bool)    # pos, ROI-mean, first-of-scan
    sig_warn = QtCore.pyqtSignal(str, str)               # (title, message) -> modal warning

    def __init__(self, stages_panel, frame_source,
                 bg_provider=None, save_dir_provider=None,
                 meta_provider=None, save_dir: str = r"D:\CAMERA\extended") -> None:
        super().__init__()
        self.sp = stages_panel
        self.frame_source = frame_source
        self.bg_provider = bg_provider        # () -> (background_frame|None, subtract_bool)
        self.save_dir_provider = save_dir_provider  # () -> current save folder (camera)
        self.meta_provider = meta_provider    # () -> dict of camera metadata
        self.save_dir = save_dir              # fallback if no provider
        self._scan_meta = {}
        self._cam_meta = {}
        self.background_map = None
        self.background_subtracted = False
        self._abort = False
        self._paused = False
        self._running = False
        self._restoring = False
        self._low_disk_warned = False
        self._scan_thread = None
        self.live_monitor = None
        self.results = []                     # last run: one dict per sweep
        self._run_folder = None
        self._run_stamp = None
        self._save_fname = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._build_scan_group())
        layout.addWidget(self._build_positions_group())
        layout.addWidget(self._build_config_group())
        layout.addWidget(self._build_run_group())

        # Persist everything between runs: restore first, THEN bind the saves.
        # Restoring a widget fires its own change signal, which would run
        # _save_settings and write the still-default value of every widget not
        # restored yet, wiping the saved state. Ignore saves until it is done.
        self._settings = QtCore.QSettings("MIR_CAMERA", "ExtendedResolution")
        self._restoring = True
        try:
            self._restore_settings()
        finally:
            self._restoring = False
        # The range rows connect their own spin boxes in _add_range, since rows
        # can appear after this point.
        for widget in [self.spin_frames, *self.spin_out, *self.spin_in]:
            widget.valueChanged.connect(self._save_settings)
        for chk in self._persisted_checks().values():
            chk.toggled.connect(self._save_settings)
        self.edit_filename.editingFinished.connect(self._save_settings)
        self.edit_dir.editingFinished.connect(self._save_settings)

        self.sig_status.connect(self._on_status)
        self.sig_done.connect(self._on_done)
        self.sig_point.connect(self._on_point)
        self.sig_warn.connect(self._on_warn)
        self._update_derived()

    # -- groups --------------------------------------------------------------
    def _build_scan_group(self) -> QGroupBox:
        g = QGroupBox("TWINS interferometer scan")
        v = QVBoxLayout(g)

        # One block per wedge range. Range 1 always exists; the others are
        # added and removed by the buttons below.
        self.range_rows = []
        self.ranges_box = QVBoxLayout()
        self.ranges_box.setContentsMargins(0, 0, 0, 0)
        self.ranges_box.setSpacing(2)
        v.addLayout(self.ranges_box)
        self._add_range(DEFAULT_START_MM, DEFAULT_STOP_MM, DEFAULT_N_STEPS)
        # Range 1's widgets keep the names the rest of the panel and the saved
        # settings have always used.
        self.spin_start = self.range_rows[0]["start"]
        self.spin_stop = self.range_rows[0]["stop"]
        self.spin_steps = self.range_rows[0]["steps"]

        self.btn_add_range = QPushButton("+ Add range")
        self.btn_add_range.setToolTip(
            "Acquire a second (third, ...) wedge sweep, e.g. -5 .. -3 mm and "
            "then 10 .. 12 mm.\n\n"
            "Every range is swept in every configuration and saved to its own "
            "file, so 2 ranges x 7 configurations = 14 files.")
        self.btn_add_range.clicked.connect(self._on_add_range)
        v.addWidget(self.btn_add_range)

        row = QHBoxLayout()
        self.spin_frames = QSpinBox(); self.spin_frames.setRange(1, 200); self.spin_frames.setValue(1)
        self.spin_frames.setToolTip("Camera frames averaged at every wedge step")
        row.addWidget(QLabel("Frames/point")); row.addWidget(self.spin_frames); row.addStretch()
        v.addLayout(row)
        return g

    def _build_positions_group(self) -> QGroupBox:
        g = QGroupBox("Thorlabs motor positions (mm)")
        grid = QGridLayout(g)
        note = QLabel("Defined once, remembered: Out = optic clear of the beam, "
                      "In = optic in the beam (z1, z2, z3). Read the positions "
                      "off the Plate stages tab.")
        note.setStyleSheet("color:#888; font-size:11px;")
        note.setWordWrap(True)
        grid.addWidget(note, 0, 0, 1, 3)
        grid.addWidget(QLabel("Motor"), 1, 0)
        grid.addWidget(QLabel("Out (no optics)"), 1, 1)
        grid.addWidget(QLabel("In (z)"), 1, 2)
        self.spin_out, self.spin_in = [], []
        motors = list(getattr(self.sp, "motors", []))
        for i in range(N_MOTORS):
            travel = motors[i].travel_mm if i < len(motors) else 50.0
            name = motors[i].name if i < len(motors) else f"Motor {i + 1}"
            s_out = self._motor_spin(0.0, travel)
            s_in = self._motor_spin(0.0, travel)
            s_in.setToolTip(f"z{i + 1}: fixed position of {name} when its optic is in the beam")
            grid.addWidget(QLabel(f"{name}  (z{i + 1})"), 2 + i, 0)
            grid.addWidget(s_out, 2 + i, 1)
            grid.addWidget(s_in, 2 + i, 2)
            self.spin_out.append(s_out)
            self.spin_in.append(s_in)
        return g

    def _build_config_group(self) -> QGroupBox:
        g = QGroupBox("Configurations (acquired in this order, with the file suffix)")
        v = QVBoxLayout(g)
        self.chk_cfg = []
        for k, (label, _mask, tag) in enumerate(CONFIGURATIONS):
            chk = QCheckBox(f"{k + 1}.  {label}    \u2192  _{tag}")
            chk.setChecked(True)
            chk.toggled.connect(self._update_derived)
            v.addWidget(chk)
            self.chk_cfg.append(chk)
        self.lbl_cfg = QLabel("")
        self.lbl_cfg.setStyleSheet("color:#888; font-size:11px;")
        self.lbl_cfg.setWordWrap(True)
        v.addWidget(self.lbl_cfg)
        return g

    def _build_run_group(self) -> QGroupBox:
        g = QGroupBox("Run")
        v = QVBoxLayout(g)
        row = QHBoxLayout()
        self.btn_run = QPushButton("Acquire")
        self.btn_run.clicked.connect(self._start)
        self.btn_pause = QPushButton("Pause"); self.btn_pause.setEnabled(False)
        self.btn_pause.setToolTip("Hold the run before the next sweep "
                                  "(the current wedge scan finishes first). "
                                  "Press again to resume.")
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop)
        row.addWidget(self.btn_run); row.addWidget(self.btn_pause); row.addWidget(self.btn_stop)
        v.addLayout(row)
        row_dir = QHBoxLayout()
        self.edit_dir = QLineEdit(self._camera_dir())
        self.edit_dir.setToolTip(
            "Where this measurement's files are written. Each Acquire creates "
            "<date>.<filename>/ inside it. Leave empty to follow the camera "
            "panel's save folder.")
        self.btn_dir = QPushButton("Browse...")
        self.btn_dir.clicked.connect(self._browse_dir)
        row_dir.addWidget(QLabel("Save folder"))
        row_dir.addWidget(self.edit_dir, 1)
        row_dir.addWidget(self.btn_dir)
        v.addLayout(row_dir)
        row4 = QHBoxLayout()
        self.edit_filename = QLineEdit("extended")
        self.edit_filename.setToolTip(
            "Base filename; each sweep is saved as <date>.<filename>_<tag>.npz "
            "in the run folder (tag = none, 6mm, 13mm, 19mm, 6_19mm, 13_19mm, "
            "6_13_19mm), plus _r1, _r2, ... when there is more than one range.")
        row4.addWidget(QLabel("Filename")); row4.addWidget(self.edit_filename, 1)
        v.addLayout(row4)
        self.progress = QProgressBar(); v.addWidget(self.progress)
        self.lbl_status = QLabel("idle"); self.lbl_status.setStyleSheet("color:#888; font-size:11px;")
        self.lbl_status.setWordWrap(True); v.addWidget(self.lbl_status)
        return g

    # -- wedge ranges (as the lock-in app's Scan group) ----------------------
    def _mm_spin(self, val):
        """Wedge position: limited to the software travel (may be negative)."""
        s = QDoubleSpinBox(); s.setRange(TRAVEL_MIN_MM, TRAVEL_MAX_MM)
        s.setDecimals(3); s.setSingleStep(0.1); s.setValue(val); s.setSuffix(" mm")
        s.setToolTip(f"Travel limits (instruments/twins_stage.py): "
                     f"{TRAVEL_MIN_MM} .. {TRAVEL_MAX_MM} mm")
        return s

    def _add_range(self, start: float = DEFAULT_START_MM, stop: float = DEFAULT_STOP_MM,
                   steps: int = DEFAULT_N_STEPS) -> dict:
        """Append one Start/Stop/Steps block and return its widget bundle."""
        frame = QWidget()
        grid = QGridLayout(frame)
        grid.setContentsMargins(0, 2, 0, 2)
        grid.setSpacing(4)

        title = QLabel("Sweep")
        title.setStyleSheet("font-weight:600;")
        btn_del = QPushButton("\u2715")
        btn_del.setFixedWidth(26)
        btn_del.setToolTip("Remove this range")
        grid.addWidget(title, 0, 0, 1, 2)
        grid.addWidget(btn_del, 0, 2)

        s_start = self._mm_spin(start)
        grid.addWidget(QLabel("Start"), 1, 0)
        grid.addWidget(s_start, 1, 1)
        b_start = QPushButton("Here")
        b_start.setFixedWidth(46)
        b_start.setToolTip("Set from the wedge's current position")
        b_start.clicked.connect(lambda: self._use_current(s_start))
        grid.addWidget(b_start, 1, 2)

        s_stop = self._mm_spin(stop)
        grid.addWidget(QLabel("Stop"), 2, 0)
        grid.addWidget(s_stop, 2, 1)
        b_stop = QPushButton("Here")
        b_stop.setFixedWidth(46)
        b_stop.setToolTip("Set from the wedge's current position")
        b_stop.clicked.connect(lambda: self._use_current(s_stop))
        grid.addWidget(b_stop, 2, 2)

        s_steps = QSpinBox()
        s_steps.setRange(3, 1000000)
        s_steps.setValue(int(steps))
        grid.addWidget(QLabel("Steps"), 3, 0)
        grid.addWidget(s_steps, 3, 1)
        lbl_step = QLabel("-- \u00b5m")
        lbl_step.setStyleSheet("font-weight:600;")
        lbl_step.setToolTip("Step size")
        grid.addWidget(lbl_step, 3, 2)

        # Connected only now: the setValue calls above would otherwise run
        # _update_derived against widgets __init__ has not built yet.
        for s in (s_start, s_stop, s_steps):
            s.valueChanged.connect(self._update_derived)
            s.valueChanged.connect(self._save_settings)

        entry = dict(frame=frame, title=title, start=s_start, stop=s_stop,
                     steps=s_steps, lbl_step=lbl_step, btn_del=btn_del)
        btn_del.clicked.connect(lambda: self._remove_range(entry))
        self.range_rows.append(entry)
        self.ranges_box.addWidget(frame)
        self._renumber_ranges()
        return entry

    def _renumber_ranges(self) -> None:
        """Retitle the blocks and show the file suffix each one will get."""
        single = len(self.range_rows) == 1
        for i, row in enumerate(self.range_rows):
            row["title"].setText(
                "Sweep" if single else f"Range {i + 1}    \u2192  _r{i + 1}")
            row["btn_del"].setVisible(not single)
        if hasattr(self, "btn_add_range"):
            self.btn_add_range.setEnabled(
                len(self.range_rows) < MAX_RANGES and not self._running)

    def _on_add_range(self) -> None:
        if len(self.range_rows) >= MAX_RANGES or self._running:
            return
        last = self.range_rows[-1]
        self._add_range(last["start"].value(), last["stop"].value(),
                        last["steps"].value())
        self._update_derived()
        self._save_settings()

    def _remove_range(self, entry: dict) -> None:
        if len(self.range_rows) <= 1 or self._running:
            return
        self.range_rows.remove(entry)
        entry["frame"].setParent(None)
        entry["frame"].deleteLater()
        self.spin_start = self.range_rows[0]["start"]
        self.spin_stop = self.range_rows[0]["stop"]
        self.spin_steps = self.range_rows[0]["steps"]
        self._renumber_ranges()
        self._update_derived()
        self._save_settings()

    def _ranges(self) -> list:
        """[(start_mm, stop_mm, steps), ...] in acquisition order."""
        return [(r["start"].value(), r["stop"].value(), r["steps"].value())
                for r in self.range_rows]

    def _use_current(self, spin: QDoubleSpinBox) -> None:
        """Copy the wedge's current position into a Start/Stop box."""
        twins = getattr(self.sp, "twins", None)
        if twins is None or not getattr(twins, "is_connected", False):
            self.sig_status.emit("wedge position unknown (TWINS not connected)")
            return
        try:
            spin.setValue(float(twins.get_position()))
        except Exception as e:  # noqa: BLE001
            self.sig_status.emit(f"cannot read the wedge position: {e}")

    # -- helpers -------------------------------------------------------------
    def _motor_spin(self, val, travel):
        s = QDoubleSpinBox(); s.setRange(0.0, float(travel)); s.setDecimals(4)
        s.setSingleStep(0.1); s.setValue(val); s.setSuffix(" mm")
        return s

    def _camera_dir(self) -> str:
        return (self.save_dir_provider() if self.save_dir_provider
                else None) or self.save_dir

    def _measure_dir(self) -> str:
        typed = self.edit_dir.text().strip() if hasattr(self, "edit_dir") else ""
        return typed or self._camera_dir()

    def _browse_dir(self) -> None:
        start = self._measure_dir()
        if not os.path.isdir(start):
            start = ""
        chosen = QFileDialog.getExistingDirectory(
            self, "Folder for extended-resolution measurements", start)
        if chosen:
            self.edit_dir.setText(os.path.normpath(chosen))
            self._save_settings()

    def _selected_configs(self) -> list:
        """[(index, label, in_mask, tag), ...] for the ticked configurations, in order."""
        return [(k, label, mask, tag) for k, (label, mask, tag) in enumerate(CONFIGURATIONS)
                if self.chk_cfg[k].isChecked()]

    def _update_derived(self, *_a) -> None:
        """Per-range step size and the sweeps / points summary."""
        ranges = self._ranges()
        for row, (start, stop, n) in zip(self.range_rows, ranges):
            row["lbl_step"].setText(
                f"{abs(stop - start) / (n - 1) * 1000:.3g} \u00b5m" if n > 1 else "-- \u00b5m")
        if not hasattr(self, "lbl_cfg"):
            return
        n_cfg = len(self._selected_configs())
        n_rng = len(ranges)
        points = sum(n for _a, _b, n in ranges)
        self.lbl_cfg.setText(
            f"{n_cfg} configuration(s) x {n_rng} range(s) = {n_cfg * n_rng} sweeps, "
            f"{n_cfg * points} wedge points, {n_cfg * n_rng} files")

    # -- persistence ---------------------------------------------------------
    def _persisted_spins(self) -> dict:
        d = {"ext_frames": self.spin_frames}
        # Range 1 keeps the original keys, so a setup saved before ranges
        # existed still comes back.
        for i, row in enumerate(self.range_rows):
            pre = "ext_" if i == 0 else f"ext_range{i}_"
            d[f"{pre}start"] = row["start"]
            d[f"{pre}stop"] = row["stop"]
            d[f"{pre}steps"] = row["steps"]
        for i in range(N_MOTORS):
            d[f"ext_motor{i}_out"] = self.spin_out[i]
            d[f"ext_motor{i}_in"] = self.spin_in[i]
        return d

    def _persisted_checks(self) -> dict:
        return {f"ext_cfg{k}_on": chk for k, chk in enumerate(self.chk_cfg)}

    def _restore_settings(self) -> None:
        try:
            n_ranges = int(self._settings.value("ext_n_ranges", 1))
        except (TypeError, ValueError):
            n_ranges = 1
        while len(self.range_rows) < max(1, min(n_ranges, MAX_RANGES)):
            self._add_range()          # values come from the loop below
        for key, widget in self._persisted_spins().items():
            val = self._settings.value(key, None)
            if val is None:
                continue
            try:
                cast = int if isinstance(widget, QSpinBox) else float
                widget.setValue(cast(val))
            except (TypeError, ValueError):
                pass
        for key, chk in self._persisted_checks().items():
            v = self._settings.value(key, None)
            if v is not None:
                chk.setChecked(str(v).lower() == "true")
        fn = self._settings.value("ext_filename", None)
        if fn is not None:
            self.edit_filename.setText(str(fn))
        d = self._settings.value("ext_dir", None)
        if d is not None and str(d).strip():
            self.edit_dir.setText(str(d))

    def _save_settings(self, *args) -> None:
        if self._restoring:
            return
        self._settings.setValue("ext_n_ranges", len(self.range_rows))
        for key, widget in self._persisted_spins().items():
            self._settings.setValue(key, widget.value())
        for key, chk in self._persisted_checks().items():
            self._settings.setValue(key, chk.isChecked())
        self._settings.setValue("ext_filename", self.edit_filename.text())
        self._settings.setValue("ext_dir", self.edit_dir.text())
        # Write through now rather than waiting for Qt to flush at exit, so a
        # crash mid-measurement does not lose the scan setup.
        self._settings.sync()

    # -- run -----------------------------------------------------------------
    def _set_running(self, running: bool) -> None:
        self._running = running
        self.btn_run.setEnabled(not running)
        self.btn_pause.setEnabled(running)
        self.btn_stop.setEnabled(running)
        # The worker read the ranges before it started, so editing them
        # mid-run would be misleading rather than harmful -- but adding or
        # removing one looks like it should take effect, so those are locked.
        self.btn_add_range.setEnabled(
            not running and len(self.range_rows) < MAX_RANGES)
        for row in self.range_rows:
            row["btn_del"].setEnabled(not running)

    def _start(self) -> None:
        if self._running:
            return
        if not getattr(self.sp.twins, "is_connected", False):
            self.sig_status.emit("TWINS stage not connected")
            return
        motors = list(getattr(self.sp, "motors", []))[:N_MOTORS]
        if len(motors) < N_MOTORS:
            self.sig_status.emit("the stages panel does not provide three Thorlabs motors")
            return
        missing = [m.name for m in motors if not getattr(m, "is_connected", False)]
        if missing:
            self.sig_status.emit(f"Thorlabs motor(s) not connected: {', '.join(missing)}"
                                 " -- connect them on the Plate stages tab")
            return
        configs = self._selected_configs()
        if not configs:
            self.sig_status.emit("no configuration ticked")
            return
        ranges = self._ranges()
        flat = [i + 1 for i, (a, b, _n) in enumerate(ranges) if a == b]
        if flat:
            self.sig_status.emit(
                "range " + ", ".join(str(i) for i in flat)
                + ": start and stop are the same position")
            return
        if self.frame_source() is None:
            self.sig_status.emit("No live frame -- start the camera first")
            return
        out = [s.value() for s in self.spin_out]
        z = [s.value() for s in self.spin_in]
        bad = [f"{m.name} {tag} = {v:.4f} mm (travel 0 .. {m.travel_mm:g})"
               for i, m in enumerate(motors)
               for tag, v in (("Out", out[i]), ("In", z[i]))
               if hasattr(m, "in_travel") and not m.in_travel(v)]
        if bad:
            self.sig_status.emit("outside travel: " + "; ".join(bad))
            return
        bg, bg_sub = self.bg_provider() if self.bg_provider else (None, False)
        bg = None if bg is None else np.asarray(bg, dtype=np.float32)
        self._cam_meta = (self.meta_provider() or {}) if self.meta_provider else {}

        params = dict(
            ranges=ranges, frames=self.spin_frames.value(),
            background=bg, bg_subtract=bool(bg_sub and bg is not None),
            out=out, z=z, configs=configs,
        )
        points = sum(n for _a, _b, n in ranges)
        self._save_fname = self.edit_filename.text().strip() or "extended"
        self._scan_meta = dict(
            measurement="extended_resolution",
            # Range 1 under the keys the files have always had; every range
            # under `ranges`, and the one this file holds under range_*.
            start_mm=ranges[0][0], stop_mm=ranges[0][1], n_steps=ranges[0][2],
            step_um=(abs(ranges[0][1] - ranges[0][0]) / (ranges[0][2] - 1) * 1000
                     if ranges[0][2] > 1 else None),
            ranges=[dict(index=r + 1, start_mm=a, stop_mm=b, n_steps=n,
                         step_um=abs(b - a) / (n - 1) * 1000 if n > 1 else None)
                    for r, (a, b, n) in enumerate(ranges)],
            ranges_in_run=len(ranges),
            frames_per_point=params["frames"],
            binning=self._cam_meta.get("binning"),
            background_subtracted=params["bg_subtract"],
            motor_names=[m.name for m in motors],
            motor_serials=[m.serial for m in motors],
            motor_out_mm=list(params["out"]), motor_in_mm=list(params["z"]),
            configurations=[dict(index=k + 1, label=label, tag=tag, motors_in=list(mask))
                            for k, label, mask, tag in configs],
            filename=self._save_fname,
        )
        camera_folder = self._measure_dir()
        frame = self.frame_source()
        hb, wb = (int(frame.shape[0]), int(frame.shape[1])) if frame is not None else (0, 0)
        est_gb = len(configs) * points * hb * wb * 4 / 1e9
        free_gb = _free_gb(camera_folder)
        if free_gb is not None and (free_gb < est_gb * 1.1 or free_gb < LOW_DISK_ABORT_GB):
            drive = os.path.splitdrive(os.path.abspath(camera_folder))[0] or camera_folder
            ans = QMessageBox.warning(
                self, "Low disk space",
                f"This acquisition needs roughly {est_gb:.1f} GB, but only "
                f"{free_gb:.1f} GB is free on {drive}\\.\n\nData may fail to save "
                f"mid-scan. Proceed anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if ans != QMessageBox.StandardButton.Yes:
                self.sig_status.emit(
                    f"acquisition cancelled -- only {free_gb:.1f} GB free (need ~{est_gb:.1f} GB)")
                return
        self._save_settings()
        self._low_disk_warned = False
        self._run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._run_folder = os.path.join(camera_folder, f"{self._run_stamp}.{self._save_fname}")
        self._abort = False
        self._paused = False
        self.results = []
        self._set_running(True)
        self.btn_pause.setText("Pause")
        self.sp.freeze(True)
        self.progress.setMaximum(len(configs) * len(ranges))
        self.progress.setValue(0)
        if self.live_monitor is None:
            self.live_monitor = LiveInterferogram()
        self.live_monitor.reset()
        self.live_monitor.show(); self.live_monitor.raise_()
        self._scan_thread = threading.Thread(target=self._worker, args=(params, motors),
                                             daemon=True)
        self._scan_thread.start()

    @QtCore.pyqtSlot(float, float, bool)
    def _on_point(self, pos: float, value: float, is_first: bool) -> None:
        if self.live_monitor is None:
            return
        if is_first:
            self.live_monitor.reset()
        self.live_monitor.add_point(pos, value)

    def _stop(self) -> None:
        self._abort = True
        self._paused = False
        self.sig_status.emit("stopping...")

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        self.btn_pause.setText("Resume" if self._paused else "Pause")
        self.sig_status.emit("paused" if self._paused else "resuming...")

    def _wait_if_paused(self) -> None:
        while self._paused and not self._abort:
            time.sleep(0.1)

    # -- motors --------------------------------------------------------------
    def _move_motors(self, motors, targets) -> list:
        """Send all motors to their targets at once, then wait until every one
        has stopped within MOTOR_SETTLE_TOL_MM. Returns the measured positions.
        Raises on a refused move or a timeout so the run stops rather than
        scanning with an optic half-way in."""
        for m, t in zip(motors, targets):
            if not m.move_to_mm(float(t), wait=False):
                raise RuntimeError(f"{m.name}: move to {t:.4f} mm refused "
                                   "(not homed or outside travel)")
        deadline = time.time() + MOTOR_MOVE_TIMEOUT_S
        while True:
            pos = [m.get_position_mm() for m in motors]
            arrived = [abs(pm - t) <= MOTOR_SETTLE_TOL_MM and not m.is_moving()
                       for m, pm, t in zip(motors, pos, targets)]
            if all(arrived):
                return pos
            if self._abort:
                for m in motors:
                    m.stop()
                raise RuntimeError("aborted while moving the motors")
            if time.time() > deadline:
                late = ", ".join(f"{m.name} at {pm:.4f} (target {t:.4f})"
                                 for m, pm, t, ok in zip(motors, pos, targets, arrived) if not ok)
                raise RuntimeError(f"motor move timed out: {late}")
            time.sleep(0.1)

    # -- worker --------------------------------------------------------------
    def _worker(self, p: dict, motors) -> None:
        results = []
        try:
            scanner = TwinsScanner(self.sp.twins, self.frame_source)
            bg = p["background"]
            bg_for_scan = bg if p["bg_subtract"] else None
            self.background_subtracted = bool(p["bg_subtract"] and bg is not None)
            self.background_map = None if bg is None else np.asarray(bg, dtype=np.float32)
            os.makedirs(self._run_folder, exist_ok=True)

            for m in motors:
                if not getattr(m, "is_homed", True):
                    self.sig_status.emit(f"homing {m.name}...")
                    m.home()

            ranges = p["ranges"]
            n_cfg, n_rng = len(p["configs"]), len(ranges)
            total = n_cfg * n_rng                      # sweeps in this run
            sweep = 0
            # Configurations outside, ranges inside: moving the motors is the
            # slow part, so every range is swept while the optics stay put.
            for k, (idx, label, mask, tag) in enumerate(p["configs"]):
                self._wait_if_paused()
                if self._abort:
                    break
                targets = [p["z"][i] if mask[i] else p["out"][i] for i in range(N_MOTORS)]
                cfg_prefix = f"cfg {k + 1}/{n_cfg} [{label}]"
                self.sig_status.emit(
                    f"pt {sweep + 1}/{total} {cfg_prefix}: moving motors to "
                    + ", ".join(f"{t:.3f}" for t in targets) + " mm")
                actual = self._move_motors(motors, targets)

                for r, (r_start, r_stop, r_n) in enumerate(ranges):
                    self._wait_if_paused()
                    if self._abort:
                        break
                    sweep += 1
                    rng_tag = f"_r{r + 1}" if n_rng > 1 else ""
                    prefix = (f"pt {sweep}/{total} {cfg_prefix}"
                              + (f" range {r + 1}/{n_rng}" if n_rng > 1 else ""))

                    def prog(i, tot, pos, value, _pre=prefix):
                        self.sig_status.emit(f"{_pre}: wedge point {i}/{tot}")
                        self.sig_point.emit(float(pos), float(value), i == 1)

                    positions, datacube = scanner.scan_cube(
                        r_start, r_stop, r_n, None,
                        frames_avg=p["frames"], background=bg_for_scan,
                        progress=prog, should_abort=lambda: self._abort,
                        status_cb=lambda m, _pre=prefix: self.sig_status.emit(f"{_pre}: {m}"))
                    if datacube is None or len(positions) < 3:
                        continue
                    res = dict(index=idx, label=label, tag=tag, motors_in=list(mask),
                               range_index=r + 1, ranges_in_run=n_rng,
                               range_start_mm=float(r_start), range_stop_mm=float(r_stop),
                               range_steps=int(r_n), suffix=f"_{tag}{rng_tag}",
                               motor_targets_mm=list(targets), motor_positions_mm=list(actual),
                               positions=np.asarray(positions, dtype=float),
                               datacube=np.asarray(datacube))
                    try:
                        # Saved per sweep rather than at the end, so an aborted
                        # run keeps what it already acquired.
                        res["path"] = self._save_config_npz(res)
                        self.sig_status.emit(
                            f"{prefix}: saved {os.path.basename(res['path'])}")
                    except Exception as e:  # noqa: BLE001
                        self.sig_status.emit(f"{prefix}: SAVE FAILED: {e}")
                    results.append(res)

                    free = _free_gb(self._run_folder)
                    if free is not None and free < LOW_DISK_ABORT_GB:
                        self.sig_warn.emit(
                            "Disk full - acquisition stopped",
                            f"Only {free:.2f} GB free on the save drive. Stopping to avoid "
                            f"corrupt saves. {sweep} of {total} sweeps were acquired.")
                        self.sig_status.emit(f"ABORTED: disk full ({free:.2f} GB free)")
                        self._abort = True
                        break
                    if (free is not None and free < LOW_DISK_WARN_GB
                            and not self._low_disk_warned):
                        self._low_disk_warned = True
                        self.sig_warn.emit(
                            "Low disk space",
                            f"Only {free:.1f} GB free on the save drive - free up space "
                            f"or this acquisition may fail to finish saving.")
        except Exception as e:  # noqa: BLE001
            self.sig_status.emit(f"error: {e}")
        self.sig_done.emit(results)

    # -- saving --------------------------------------------------------------
    def _save_config_npz(self, res: dict) -> str:
        """One sweep -> <run-stamp>.<filename>_<tag>[_r<k>].npz in the run
        folder, e.g. 20261119_142530.extended_6_19mm_r2.npz (same tags and
        range suffix as the lock-in app)."""
        suffix = res.get("suffix") or f"_{res['tag']}"
        stem = os.path.join(self._run_folder, f"{self._run_stamp}.{self._save_fname}{suffix}")
        datacube = np.asarray(res["datacube"])
        meta = dict(self._scan_meta or {})
        meta.update(config_index=res["index"] + 1, config_label=res["label"],
                    config_tag=res["tag"], motors_in=list(res["motors_in"]),
                    range_index=int(res.get("range_index", 1)),
                    ranges_in_run=int(res.get("ranges_in_run", 1)),
                    range_start_mm=res.get("range_start_mm"),
                    range_stop_mm=res.get("range_stop_mm"),
                    range_steps=res.get("range_steps"),
                    motor_targets_mm=[float(v) for v in res["motor_targets_mm"]],
                    motor_positions_mm=[float(v) for v in res["motor_positions_mm"]],
                    n_positions=int(datacube.shape[0]), cube_shape=list(datacube.shape),
                    saved_local_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        if self._cam_meta:
            meta["camera"] = self._cam_meta
        kw = dict(
            raw_interferogram=datacube,                       # (n_pos, h, w)
            twins_positions_mm=np.asarray(res["positions"]),  # measured wedge positions
            roi_mean=datacube.reshape(datacube.shape[0], -1).mean(axis=1),
            config_index=int(res["index"] + 1),
            config_label=str(res["label"]),
            config_tag=str(res["tag"]),
            range_index=int(res.get("range_index", 1)),
            motors_in=np.asarray(res["motors_in"], bool),
            motor_targets_mm=np.asarray(res["motor_targets_mm"], float),
            motor_positions_mm=np.asarray(res["motor_positions_mm"], float),
            metadata=np.array(meta, dtype=object),
            metadata_json=json.dumps(meta, default=str, indent=2))
        if self.background_map is not None:
            kw["background"] = np.asarray(self.background_map)
            kw["background_subtracted"] = bool(self.background_subtracted)
        np.savez(stem + ".npz", **kw)   # uncompressed: fast, raw barely compresses
        return stem + ".npz"

    def _save_run_json(self, results) -> str:
        meta = dict(self._scan_meta or {})
        meta.update(
            run_folder=self._run_folder,
            n_acquired=len(results), aborted=bool(self._abort),
            files=[os.path.basename(r.get("path", "")) for r in results],
            acquired=[dict(config_index=r["index"] + 1, label=r["label"], tag=r["tag"],
                           range_index=int(r.get("range_index", 1)),
                           motor_positions_mm=[float(v) for v in r["motor_positions_mm"]],
                           n_positions=int(len(r["positions"])))
                      for r in results],
            saved_local_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        if self._cam_meta:
            meta["camera"] = self._cam_meta
        path = os.path.join(self._run_folder, f"{self._run_stamp}.{self._save_fname}_run.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, default=str, indent=2)
        return path

    # -- signal slots --------------------------------------------------------
    @QtCore.pyqtSlot(str)
    def _on_status(self, msg: str) -> None:
        self.lbl_status.setText(msg)
        if msg.startswith("pt "):
            try:
                # "pt k/total ...": sweeps finished so far = k - 1 while the
                # k-th is running, k once its file is saved.
                k = int(msg.split()[1].split("/")[0])
                self.progress.setValue(k if ": saved " in msg else k - 1)
            except Exception:  # noqa: BLE001
                pass

    @QtCore.pyqtSlot(str, str)
    def _on_warn(self, title: str, message: str) -> None:
        QMessageBox.warning(self, title, message)

    @QtCore.pyqtSlot(object)
    def _on_done(self, results) -> None:
        self._set_running(False)
        self.btn_pause.setText("Pause")
        self._paused = False
        self.sp.freeze(False)
        self.results = list(results or [])
        if not self.results:
            self.lbl_status.setText("no data (aborted or scan failed)")
            return
        try:
            self._save_run_json(self.results)
        except Exception as e:  # noqa: BLE001
            self.lbl_status.setText(f"done, but run summary not written: {e}")
            return
        self.progress.setValue(len(self.results))
        shape = self.results[0]["datacube"].shape
        self.lbl_status.setText(
            f"done: {len(self.results)} sweep(s), cube {shape} (pos x h x w)"
            f"{' -- ABORTED early' if self._abort else ''}  |  saved in {self._run_folder}")

    def shutdown(self) -> None:
        """Abort a running acquisition and join its thread BEFORE the caller
        disconnects the stages (the worker drives the TWINS + Thorlabs DLLs)."""
        self._abort = True
        t = self._scan_thread
        if t is not None and t.is_alive():
            t.join(timeout=10.0)
        if self.live_monitor is not None:
            self.live_monitor.close()
