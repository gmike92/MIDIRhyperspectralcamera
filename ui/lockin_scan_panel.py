"""Scan panel: sweep the MCS2 stage, record the SR865A at every position.

Owns the scan parameters, the run/stop buttons and saving. The scan itself runs
on a worker thread (`instruments.lockin_scan.StepScanner`); progress comes
back through Qt signals so the main window can grow the trace live, point by
point, exactly the way the camera app grew its interferogram.

Both instrument panels are frozen for the duration of a scan: their poll timers
stop and their controls grey out, so the scan thread is the only thing talking
to either device.

A measurement is **one or more stage ranges × one or more plate configurations**,
and every combination lands in its own file:

- a *range* is a Start/Stop/Steps sweep. Add more than one to cover separate
  intervals (0 .. 2 mm and 3 .. 5 mm, say) without re-running the panel by hand.
- before each *plate configuration* the three Thorlabs plate motors are driven
  to a fixed set of positions, so the same sweeps are recorded with different
  optics in the beam. The configuration set, the Out/In position model and the
  simultaneous motor move are the same as the camera app's extended-resolution
  Measure tab (`ui/measure_extended.py` on the extended-resolution branch), so
  runs from the two apps line up configuration by configuration.

Configurations are the outer loop and ranges the inner one, because moving the
plates is the slow part: every range is swept while the plates stay put.
"""
from __future__ import annotations

import csv
import json
import os
import threading
import time
from datetime import datetime

import numpy as np
from PyQt6 import QtCore
from PyQt6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from instruments.lockin_scan import (
    DEFAULT_DWELL_S, StepScanner, dwell_warning,
)

DEFAULT_SAVE_DIR = r"D:\LOCKIN"

#: Plate configurations in acquisition order:
#: (label, which plates are IN, filename tag).
#: Same set and order as the extended-resolution camera app. The tag names the
#: plate thicknesses standing in the beam, so a filename says what produced it
#: without a lookup table: `..._none`, `..._6mm`, ..., `..._6_13_19mm`.
PLATE_CONFIGURATIONS = [
    ("none  (all plates out)", (False, False, False), "none"),
    ("P1  (z1, 6 mm)", (True, False, False), "6mm"),
    ("P2  (z2, 13 mm)", (False, True, False), "13mm"),
    ("P3  (z3, 19 mm)", (False, False, True), "19mm"),
    ("P1 + P3  (6 + 19 mm)", (True, False, True), "6_19mm"),
    ("P2 + P3  (13 + 19 mm)", (False, True, True), "13_19mm"),
    ("P1 + P2 + P3  (6 + 13 + 19 mm)", (True, True, True), "6_13_19mm"),
]
N_PLATES = 3

#: Stage ranges one measurement may hold. A cap only so the panel cannot be
#: grown past the point where it still fits on screen.
MAX_RANGES = 8

# A plate counts as arrived when it reports no motion and sits within this
# distance of its target. All three are commanded at once and then waited on
# together, so a configuration change costs one move, not three.
PLATE_SETTLE_TOL_MM = 0.002
PLATE_MOVE_TIMEOUT_S = 90.0


class LockInScanPanel(QWidget):
    """Scan setup, execution and saving."""

    sig_progress = QtCore.pyqtSignal(int, int, float, float)
    sig_scan_done = QtCore.pyqtSignal(object, object)
    sig_status = QtCore.pyqtSignal(str)
    sig_running = QtCore.pyqtSignal(bool)
    sig_saved = QtCore.pyqtSignal(str)       # so the worker can report saves

    def __init__(self, stage_panel, detector_panel, plate_panel=None,
                 save_dir: str = DEFAULT_SAVE_DIR) -> None:
        super().__init__()
        self.stage_panel = stage_panel
        self.detector_panel = detector_panel
        self.plate_panel = plate_panel
        self.save_dir = save_dir
        self.scanner = None
        self._abort = False
        self._running = False
        # Extra metadata for the file about to be written (which plate
        # configuration produced it); set by the worker before each save.
        self._extra_meta = {}
        self._cfg_prefix = ""           # status-line prefix, e.g. "cfg 2/7 "
        self._sweeps_total = 0          # configurations × ranges in this run
        self._sweeps_done = 0
        self._saved_in_worker = False   # don't autosave twice
        self._restoring = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addWidget(self._build_scan_group())
        layout.addWidget(self._build_timing_group())
        layout.addWidget(self._build_plates_group())
        layout.addWidget(self._build_save_group())
        layout.addStretch()

        self.sig_progress.connect(self._on_progress)
        self.sig_scan_done.connect(self._on_scan_done)
        self.sig_status.connect(self.lbl_status.setText)
        self.sig_saved.connect(self.lbl_saved.setText)

        self._settings = QtCore.QSettings("MIR_CAMERA", "LockInScan")
        # Restoring a widget fires its own change signal, which would run
        # _save_settings and write the still-default value of every widget not
        # restored yet, wiping the saved state. Ignore saves until it is done.
        self._restoring = True
        try:
            self._restore_settings()
        finally:
            self._restoring = False
        # The range rows connect their own spin boxes in _add_range, since rows
        # can appear after this point.
        for widget in [self.spin_dwell, *self.spin_plate_out, *self.spin_plate_in]:
            widget.valueChanged.connect(self._save_settings)
        self._update_derived()

    # -- scan parameters -----------------------------------------------------
    def _build_scan_group(self) -> QGroupBox:
        g = QGroupBox("Scan")
        v = QVBoxLayout(g)

        # One block per stage range. Range 1 always exists; the others are
        # added and removed by the buttons below.
        self.range_rows = []
        self.ranges_box = QVBoxLayout()
        self.ranges_box.setContentsMargins(0, 0, 0, 0)
        self.ranges_box.setSpacing(2)
        v.addLayout(self.ranges_box)
        self._add_range(-0.05, 0.05, 201)
        # Range 1's widgets keep the names the rest of the panel and the saved
        # settings have always used.
        self.spin_start = self.range_rows[0]["start"]
        self.spin_stop = self.range_rows[0]["stop"]
        self.spin_steps = self.range_rows[0]["steps"]

        self.btn_add_range = QPushButton("+ Add range")
        self.btn_add_range.setToolTip(
            "Acquire a second (third, ...) stage sweep, e.g. 0 .. 2 mm and then "
            "3 .. 5 mm.\n\n"
            "Every range is swept in every plate configuration and saved to its "
            "own file, so 2 ranges × 7 configurations = 14 files.")
        self.btn_add_range.clicked.connect(self._on_add_range)
        v.addWidget(self.btn_add_range)

        grid = QGridLayout()
        self.lbl_channel = QLabel("R")
        self.lbl_channel.setToolTip("Set on the Lock-in tab (Reading → Channel)")
        grid.addWidget(QLabel("Recording"), 0, 0)
        grid.addWidget(self.lbl_channel, 0, 1)

        btn_row = QHBoxLayout()
        self.btn_scan = QPushButton("Scan")
        self.btn_scan.setMinimumHeight(34)
        self.btn_scan.clicked.connect(self._start_scan)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setMinimumHeight(34)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_scan)
        btn_row.addWidget(self.btn_scan)
        btn_row.addWidget(self.btn_stop)
        grid.addLayout(btn_row, 1, 0, 1, 2)

        self.progress = QProgressBar()
        grid.addWidget(self.progress, 2, 0, 1, 2)

        self.lbl_status = QLabel("idle")
        self.lbl_status.setStyleSheet("color:#888; font-size:11px;")
        self.lbl_status.setWordWrap(True)
        grid.addWidget(self.lbl_status, 3, 0, 1, 2)
        v.addLayout(grid)
        return g

    # -- stage ranges --------------------------------------------------------
    def _pos_spin(self, value: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(-100.0, 100.0)
        s.setDecimals(5)
        s.setSingleStep(0.01)
        s.setSuffix(" mm")
        s.setValue(float(value))
        return s

    def _add_range(self, start: float = 0.0, stop: float = 0.0,
                   steps: int = 201) -> dict:
        """Append one Start/Stop/Steps block and return its widget bundle."""
        frame = QWidget()
        grid = QGridLayout(frame)
        grid.setContentsMargins(0, 2, 0, 2)
        grid.setSpacing(4)

        title = QLabel("Sweep")
        title.setStyleSheet("font-weight:600;")
        btn_del = QPushButton("✕")
        btn_del.setFixedWidth(26)
        btn_del.setToolTip("Remove this range")
        grid.addWidget(title, 0, 0, 1, 2)
        grid.addWidget(btn_del, 0, 2)

        s_start = self._pos_spin(start)
        grid.addWidget(QLabel("Start"), 1, 0)
        grid.addWidget(s_start, 1, 1)
        b_start = QPushButton("Here")
        b_start.setFixedWidth(46)
        b_start.setToolTip("Set from the stage's current position")
        b_start.clicked.connect(lambda: self._use_current(s_start))
        grid.addWidget(b_start, 1, 2)

        s_stop = self._pos_spin(stop)
        grid.addWidget(QLabel("Stop"), 2, 0)
        grid.addWidget(s_stop, 2, 1)
        b_stop = QPushButton("Here")
        b_stop.setFixedWidth(46)
        b_stop.setToolTip("Set from the stage's current position")
        b_stop.clicked.connect(lambda: self._use_current(s_stop))
        grid.addWidget(b_stop, 2, 2)

        s_steps = QSpinBox()
        s_steps.setRange(2, 100000)
        s_steps.setValue(int(steps))
        grid.addWidget(QLabel("Steps"), 3, 0)
        grid.addWidget(s_steps, 3, 1)
        lbl_step = QLabel("-- µm")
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
                "Sweep" if single else f"Range {i + 1}    →  _r{i + 1}")
            row["btn_del"].setVisible(not single)
        if hasattr(self, "btn_add_range"):
            self.btn_add_range.setEnabled(len(self.range_rows) < MAX_RANGES)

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

    # -- timing --------------------------------------------------------------
    def _build_timing_group(self) -> QGroupBox:
        g = QGroupBox("Measurement")
        grid = QGridLayout(g)

        self.spin_dwell = QDoubleSpinBox()
        self.spin_dwell.setRange(0.001, 3600.0)
        self.spin_dwell.setDecimals(3)
        self.spin_dwell.setSingleStep(0.1)
        self.spin_dwell.setValue(DEFAULT_DWELL_S)
        self.spin_dwell.setSuffix(" s")
        self.spin_dwell.setToolTip(
            "How long to stay at each position. The lock-in is read as fast as "
            "the link allows for this long, and the point is the mean of every "
            "reading taken.\n\n"
            "Longer = better averaging and a slower scan. Keep it comfortably "
            "longer than the lock-in's time constant, or the average is biased "
            "by the settling transient from the previous position.")
        self.spin_dwell.valueChanged.connect(self._update_derived)
        grid.addWidget(QLabel("Dwell time"), 0, 0)
        grid.addWidget(self.spin_dwell, 0, 1)

        self.lbl_dwell_check = QLabel("--")
        self.lbl_dwell_check.setWordWrap(True)
        self.lbl_dwell_check.setStyleSheet("color:#888; font-size:11px;")
        grid.addWidget(self.lbl_dwell_check, 1, 0, 1, 2)

        # Lock-in leftover: a counter has no quadratures. Kept (hidden, off) so
        # the panel's saved settings and layout stay identical to `LIA_mcs2`,
        # which keeps merges between the two branches painless.
        self.chk_xyr = QCheckBox("Also record X, Y, R")
        self.chk_xyr.setChecked(False)
        self.chk_xyr.setVisible(False)
        self.chk_xyr.setToolTip(
            "Average the quadratures over the same window, so the scan can be "
            "re-phased afterwards. Free when the recorded channel is X, Y or R "
            "(one SNAP? gives all of them); otherwise it halves the read rate.")
        grid.addWidget(self.chk_xyr, 2, 0, 1, 2)

        self.chk_return = QCheckBox("Return to start when done")
        self.chk_return.setChecked(False)
        grid.addWidget(self.chk_return, 3, 0, 1, 2)

        self.lbl_estimate = QLabel("--")
        self.lbl_estimate.setStyleSheet("color:#888; font-size:11px;")
        self.lbl_estimate.setWordWrap(True)
        grid.addWidget(QLabel("Estimate"), 4, 0)
        grid.addWidget(self.lbl_estimate, 4, 1)
        return g

    # -- plate configurations ------------------------------------------------
    def _build_plates_group(self) -> QGroupBox:
        """Out/In positions for the three plates, plus which configurations to run.

        Out and In are defined once and remembered; the configuration list says
        which plates are In for each repeat of the stage sweep.
        """
        g = QGroupBox("Plate stage configurations")
        v = QVBoxLayout(g)

        self.chk_use_plates = QCheckBox("Repeat the scan at these configurations")
        self.chk_use_plates.setToolTip(
            "Off: the ranges are swept once, and the plates are left exactly "
            "where they are.\n\n"
            "On: every range in the Scan group is swept once per ticked "
            "configuration, with the three plates driven to their Out/In "
            "positions first. Each sweep is saved to its own file as soon as it "
            "finishes, so an aborted run keeps everything acquired up to that "
            "point.")
        self.chk_use_plates.toggled.connect(self._on_use_plates)
        v.addWidget(self.chk_use_plates)

        self.plate_body = QWidget()
        body = QVBoxLayout(self.plate_body)
        body.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.plate_body)

        note = QLabel("Out = optic clear of the beam, In = optic in the beam "
                      "(z1, z2, z3). Read the positions off the Plate stages tab.")
        note.setStyleSheet("color:#888; font-size:11px;")
        note.setWordWrap(True)
        body.addWidget(note)

        grid = QGridLayout()
        grid.addWidget(QLabel("Plate"), 0, 0)
        grid.addWidget(QLabel("Out"), 0, 1)
        grid.addWidget(QLabel("In (z)"), 0, 2)
        self.spin_plate_out, self.spin_plate_in = [], []
        motors = list(getattr(self.plate_panel, "motors", []))
        for i in range(N_PLATES):
            travel = motors[i].travel_mm if i < len(motors) else 50.0
            name = motors[i].name if i < len(motors) else f"Plate {i + 1}"
            s_out = self._plate_spin(travel)
            s_in = self._plate_spin(travel)
            s_in.setToolTip(f"z{i + 1}: where {name} sits when its optic is in the beam")
            grid.addWidget(QLabel(f"{name} (z{i + 1})"), 1 + i, 0)
            grid.addWidget(s_out, 1 + i, 1)
            grid.addWidget(s_in, 1 + i, 2)
            self.spin_plate_out.append(s_out)
            self.spin_plate_in.append(s_in)
        body.addLayout(grid)

        body.addWidget(QLabel("Acquired in this order, with the file suffix:"))
        self.chk_cfg = []
        for k, (label, _mask, tag) in enumerate(PLATE_CONFIGURATIONS):
            chk = QCheckBox(f"{k + 1}.  {label}    →  _{tag}")
            chk.setChecked(True)
            chk.toggled.connect(self._update_derived)
            chk.toggled.connect(self._save_settings)
            body.addWidget(chk)
            self.chk_cfg.append(chk)

        self.lbl_plates = QLabel("--")
        self.lbl_plates.setStyleSheet("color:#888; font-size:11px;")
        self.lbl_plates.setWordWrap(True)
        body.addWidget(self.lbl_plates)

        self.plate_body.setEnabled(False)
        if self.plate_panel is None:
            self.chk_use_plates.setEnabled(False)
            self.chk_use_plates.setToolTip("No plate stages panel in this window.")
        return g

    def _plate_spin(self, travel: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(0.0, float(travel))
        s.setDecimals(4)
        s.setSingleStep(0.1)
        s.setSuffix(" mm")
        s.valueChanged.connect(self._update_derived)
        return s

    def _on_use_plates(self, on: bool) -> None:
        self.plate_body.setEnabled(on)
        self._update_derived()
        self._save_settings()

    def _plate_configs(self) -> list:
        """[(index, label, in_mask, tag), ...] for the ticked configurations.

        Empty when plate configurations are switched off, which is what makes
        the rest of the panel fall back to plain sweeps with the plates left
        wherever they are.
        """
        if not (self.plate_panel is not None and self.chk_use_plates.isChecked()):
            return []
        return [(k, label, mask, tag)
                for k, (label, mask, tag) in enumerate(PLATE_CONFIGURATIONS)
                if self.chk_cfg[k].isChecked()]

    # -- save ----------------------------------------------------------------
    def _build_save_group(self) -> QGroupBox:
        g = QGroupBox("Save")
        v = QVBoxLayout(g)

        v.addWidget(QLabel("Folder"))
        dir_row = QHBoxLayout()
        self.edit_save_dir = QLineEdit(self.save_dir)
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse_save_dir)
        dir_row.addWidget(self.edit_save_dir)
        dir_row.addWidget(browse)
        v.addLayout(dir_row)

        v.addWidget(QLabel("Filename"))
        self.edit_filename = QLineEdit("counter_scan")
        v.addWidget(self.edit_filename)

        self.chk_autosave = QCheckBox("Save automatically when a scan finishes")
        self.chk_autosave.setChecked(True)
        v.addWidget(self.chk_autosave)

        self.btn_save = QPushButton("Save now")
        self.btn_save.setMinimumHeight(30)
        self.btn_save.clicked.connect(lambda: self.save())
        v.addWidget(self.btn_save)

        self.lbl_saved = QLabel("nothing saved yet")
        self.lbl_saved.setStyleSheet("color:#888; font-size:11px;")
        self.lbl_saved.setWordWrap(True)
        v.addWidget(self.lbl_saved)
        return g

    def _browse_save_dir(self) -> None:
        start = self.edit_save_dir.text().strip() or self.save_dir
        chosen = QFileDialog.getExistingDirectory(self, "Select save folder", start)
        if chosen:
            self.edit_save_dir.setText(chosen)
            self._save_settings()

    # -- derived readouts ----------------------------------------------------
    def _use_current(self, spin: QDoubleSpinBox) -> None:
        pos = self.stage_panel.use_current_position()
        if pos != pos:                       # NaN: stage offline
            self.sig_status.emit("stage position unknown (not connected)")
            return
        spin.setValue(pos)

    def _current_tau(self) -> float:
        """The integration time the estimate is based on -- the counter gate --
        live from the instrument when connected, otherwise whatever the Counter
        tab is showing."""
        detector = self.detector_panel.detector
        if detector.is_connected:
            try:
                return float(detector.time_constant)
            except Exception:  # noqa: BLE001
                pass
        data = self.detector_panel.combo_tc.currentData()
        return float(data) if data else 0.1

    def _update_derived(self, *_a) -> None:
        ranges = self._ranges()
        for row, (start, stop, n) in zip(self.range_rows, ranges):
            span = abs(stop - start)
            row["lbl_step"].setText(
                f"{span / (n - 1) * 1000:.3f} µm" if n > 1 else "-- µm")
        points = sum(n for _a, _b, n in ranges)
        self.lbl_channel.setText(self.detector_panel.channel)

        dwell = self.spin_dwell.value()
        tau = self._current_tau()
        warning = dwell_warning(dwell, tau)
        if warning:
            self.lbl_dwell_check.setText(warning)
            self.lbl_dwell_check.setStyleSheet(
                "color:#c92a2a; font-size:11px; font-weight:600;")
        else:
            self.lbl_dwell_check.setText(
                f"{dwell / tau:.0f} readings of {tau:g} s per point"
                if tau > 0 else "integration time unknown (counter offline)")
            self.lbl_dwell_check.setStyleSheet("color:#888; font-size:11px;")

        # ~40 ms of stage move + handshake per point is what this rig measures;
        # it is only a rough guide, so it stays a constant rather than a setting.
        per_cfg = points * (dwell + 0.04)
        configs = self._plate_configs() if hasattr(self, "chk_use_plates") else []
        n_cfg = max(1, len(configs))
        self.lbl_estimate.setText(
            f"{dwell:g} s/point → ≈ {_fmt_duration(per_cfg)} per configuration "
            f"({points} points), {_fmt_duration(per_cfg * n_cfg)} for "
            f"{n_cfg} configurations"
            if n_cfg > 1 else
            f"{dwell:g} s/point → ≈ {_fmt_duration(per_cfg)} total "
            f"({points} points)")
        if hasattr(self, "lbl_plates"):
            n_rng = len(ranges)
            if not self.chk_use_plates.isChecked():
                self.lbl_plates.setText(
                    f"off — {n_rng} sweep(s), plates left where they are")
            elif not configs:
                self.lbl_plates.setText("no configuration ticked")
            else:
                self.lbl_plates.setText(
                    f"{len(configs)} configuration(s) × {n_rng} range(s) "
                    f"= {len(configs) * n_rng} sweeps, "
                    f"{len(configs) * points} readings, "
                    f"{len(configs) * n_rng} file sets")

    # -- run -----------------------------------------------------------------
    def _start_scan(self) -> None:
        stage = self.stage_panel.stage
        detector = self.detector_panel.detector
        if not stage.is_connected:
            self.sig_status.emit("stage not connected")
            return
        if not detector.is_connected:
            self.sig_status.emit("counter not connected")
            return
        if self._running:
            return

        # Plate configurations are validated up front: discovering a bad target
        # or an offline motor halfway through a 7-configuration run would waste
        # everything acquired after it.
        configs = self._plate_configs()
        motors = list(getattr(self.plate_panel, "motors", []))[:N_PLATES]
        plate_out = plate_in = None
        if self.plate_panel is not None and self.chk_use_plates.isChecked():
            if not configs:
                self.sig_status.emit("no plate configuration ticked")
                return
            if len(motors) < N_PLATES:
                self.sig_status.emit("the plate panel has fewer than three motors")
                return
            offline = [m.name for m in motors if not m.is_connected]
            if offline:
                self.sig_status.emit(
                    "plates not connected: " + ", ".join(offline)
                    + " -- connect them on the Plate stages tab")
                return
            plate_out = [sp.value() for sp in self.spin_plate_out]
            plate_in = [sp.value() for sp in self.spin_plate_in]
            bad = [f"{m.name} {tag} = {v:.4f} mm (travel 0 .. {m.travel_mm:g})"
                   for i, m in enumerate(motors)
                   for tag, v in (("Out", plate_out[i]), ("In", plate_in[i]))
                   if not m.in_travel(v)]
            if bad:
                self.sig_status.emit("outside travel: " + "; ".join(bad))
                return

        ranges = self._ranges()
        flat = [i + 1 for i, (a, b, _n) in enumerate(ranges) if a == b]
        if flat:
            self.sig_status.emit(
                "range " + ", ".join(str(i) for i in flat)
                + ": start and stop are the same position")
            return

        parameter = self.detector_panel.channel
        dwell = self.spin_dwell.value()
        # A photon counter has no quadratures to record alongside the point.
        record_xyr = False
        return_to_start = self.chk_return.isChecked()
        # Everything the worker needs is read HERE: it must not touch the GUI.
        save_dir = self.edit_save_dir.text().strip() or self.save_dir
        name = self.edit_filename.text().strip() or "counter_scan"
        autosave = self.chk_autosave.isChecked()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self._save_settings()
        self.scanner = StepScanner(stage, detector)
        self._abort = False
        self._extra_meta = {}
        self._cfg_prefix = ""
        self._sweeps_total = max(1, len(configs)) * len(ranges)
        self._sweeps_done = 0
        # More than one sweep means more than one file, and each is written the
        # moment it finishes rather than all of them at the end.
        self._saved_in_worker = autosave and self._sweeps_total > 1
        self._set_running(True)
        self.progress.setMaximum(ranges[0][2])
        self.progress.setValue(0)

        def _sweep(start, stop, n):
            return self.scanner.scan(
                start, stop, n,
                parameter=parameter,
                dwell_s=dwell,
                record_xyr=record_xyr,
                progress=lambda i, t, p, v: self.sig_progress.emit(i, t, p, v),
                should_abort=lambda: self._abort,
                status=lambda msg: self.sig_status.emit(self._cfg_prefix + msg))

        def _work():
            pos = val = None
            n_cfg, n_rng = len(configs), len(ranges)
            try:
                if configs:
                    self._home_plates(motors)
                # Configurations outside, ranges inside: moving the plates is
                # the slow part, so every range is swept while they stay put.
                for k, cfg in enumerate(configs or [None]):
                    if self._abort:
                        break
                    cfg_prefix, cfg_tag, cfg_meta = "", "", {}
                    if cfg is not None:
                        idx, label, mask, tag = cfg
                        cfg_prefix = f"cfg {k + 1}/{n_cfg} [{label}] "
                        cfg_tag = f"_{tag}"
                        self._cfg_prefix = cfg_prefix
                        targets = [plate_in[i] if mask[i] else plate_out[i]
                                   for i in range(N_PLATES)]
                        self.sig_status.emit(
                            cfg_prefix + "moving plates to "
                            + ", ".join(f"{t:.4f}" for t in targets) + " mm")
                        actual = self._move_plates(motors, targets)
                        cfg_meta = dict(
                            plate_config_index=idx + 1,
                            plate_config_label=label,
                            plate_config_tag=tag,
                            plate_configs_in_run=n_cfg,
                            plates_in=[bool(b) for b in mask],
                            plate_names=[m.name for m in motors],
                            plate_serials=[m.serial for m in motors],
                            plate_targets_mm=[float(t) for t in targets],
                            plate_positions_mm=[float(a) for a in actual],
                            plate_out_mm=[float(v) for v in plate_out],
                            plate_in_mm=[float(v) for v in plate_in])
                    for r, (r_start, r_stop, r_n) in enumerate(ranges):
                        if self._abort:
                            break
                        rng_tag = f"_r{r + 1}" if n_rng > 1 else ""
                        self._cfg_prefix = cfg_prefix + (
                            f"range {r + 1}/{n_rng} " if n_rng > 1 else "")
                        self._extra_meta = dict(
                            cfg_meta,
                            range_index=r + 1,
                            ranges_in_run=n_rng,
                            range_start_mm=float(r_start),
                            range_stop_mm=float(r_stop),
                            range_steps=int(r_n))
                        pos, val = _sweep(r_start, r_stop, r_n)
                        if pos is None or len(pos) == 0:
                            continue
                        self._sweeps_done += 1
                        if self._saved_in_worker:
                            # Saved per sweep rather than at the end, so an
                            # aborted run keeps what it already acquired.
                            self._write(save_dir, name, stamp=stamp,
                                        suffix=cfg_tag + rng_tag)
                self._cfg_prefix = ""
                if return_to_start and not self._abort:
                    self.sig_status.emit("returning to start...")
                    stage.move_to(ranges[0][0])
                    stage.wait_for_stop()
                self.sig_scan_done.emit(pos, val)
            except Exception as e:  # noqa: BLE001
                self.sig_status.emit(f"{self._cfg_prefix}scan error: {e}")
                self.sig_scan_done.emit(None, None)

        threading.Thread(target=_work, daemon=True).start()

    # -- plates during a run -------------------------------------------------
    def _home_plates(self, motors) -> None:
        """Home any plate that is not homed yet; it refuses to move otherwise."""
        for m in motors:
            if getattr(m, "is_homed", True):
                continue
            self.sig_status.emit(f"homing {m.name} (needed before it will move)...")
            if not m.home():
                raise RuntimeError(f"{m.name}: homing failed")
            if self._abort:
                raise RuntimeError("aborted while homing the plates")

    def _move_plates(self, motors, targets) -> list:
        """Command all three plates at once, then wait for every one to arrive.

        Raises on a refused move or a timeout rather than letting the sweep run
        with an optic halfway into the beam. Returns the measured positions.
        """
        for m, t in zip(motors, targets):
            if not m.move_to_mm(float(t), wait=False):
                raise RuntimeError(f"{m.name}: move to {t:.4f} mm refused "
                                   "(not homed or outside travel)")
        deadline = time.time() + PLATE_MOVE_TIMEOUT_S
        while True:
            pos = [m.get_position_mm() for m in motors]
            arrived = [abs(pm - t) <= PLATE_SETTLE_TOL_MM and not m.is_moving()
                       for m, pm, t in zip(motors, pos, targets)]
            if all(arrived):
                return pos
            if self._abort:
                for m in motors:
                    m.stop()
                raise RuntimeError("aborted while moving the plates")
            if time.time() > deadline:
                late = ", ".join(
                    f"{m.name} at {pm:.4f} (target {t:.4f})"
                    for m, pm, t, ok in zip(motors, pos, targets, arrived) if not ok)
                raise RuntimeError(f"plate move timed out: {late}")
            time.sleep(0.1)

    def _stop_scan(self) -> None:
        self.abort()
        self.sig_status.emit("stopping after this point...")

    def abort(self) -> None:
        """Ask a running scan to stop at the next point boundary."""
        self._abort = True

    def _set_running(self, running: bool) -> None:
        self._running = running
        self.btn_scan.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        # The worker read the ranges before it started, so editing them
        # mid-scan would be misleading rather than harmful -- but adding or
        # removing one looks like it should take effect, so those are locked.
        self.btn_add_range.setEnabled(
            not running and len(self.range_rows) < MAX_RANGES)
        for row in self.range_rows:
            row["btn_del"].setEnabled(not running)
        self.sig_running.emit(running)

    @QtCore.pyqtSlot(int, int, float, float)
    def _on_progress(self, i: int, n: int, position: float, value: float) -> None:
        # Ranges may differ in length, so the bar is rescaled per sweep.
        if self.progress.maximum() != n:
            self.progress.setMaximum(n)
        self.progress.setValue(i)
        self.lbl_status.setText(
            f"{self._cfg_prefix}point {i}/{n} @ {position:.5f} mm = {value:.6e}")

    @QtCore.pyqtSlot(object, object)
    def _on_scan_done(self, positions, values) -> None:
        self._set_running(False)
        if positions is None or len(positions) == 0:
            self.lbl_status.setText("scan aborted / no data")
            return
        requested = self.scanner.metadata.get("n_steps", len(positions))
        verb = "stopped at" if len(positions) < requested else "scan done:"
        took = _fmt_duration(self.scanner.metadata.get("duration_s", 0))
        if self._sweeps_total > 1:
            self.lbl_status.setText(
                f"{self._sweeps_done}/{self._sweeps_total} sweeps done — "
                f"last one {verb} {len(positions)}/{requested} points in {took}")
        else:
            self.lbl_status.setText(
                f"{verb} {len(positions)}/{requested} points in {took}")
        # Each sweep was already written as it finished.
        if self.chk_autosave.isChecked() and not self._saved_in_worker:
            self.save()

    @property
    def running(self) -> bool:
        return self._running

    def current_trace(self):
        """(positions, values) of the scan in progress or the last finished one."""
        if self.scanner is None:
            return None, None
        if self._running:
            return self.scanner.live_trace()
        return self.scanner.positions, self.scanner.values

    # -- saving --------------------------------------------------------------
    def save(self, quiet: bool = False) -> str:
        """Write <stamp>.<name>.csv / .npz / .json. Returns the stem, or ''."""
        if self.scanner is None or not self.scanner.has_data():
            if not quiet:
                self.lbl_saved.setText("nothing to save")
            return ""
        return self._write(self.edit_save_dir.text().strip() or self.save_dir,
                           self.edit_filename.text().strip() or "counter_scan")

    def _write(self, save_dir: str, name: str, stamp: str = "",
               suffix: str = "") -> str:
        """The file writing itself, with no widget access.

        Callable from the scan thread, which is what lets each sweep be saved
        the moment it finishes. `suffix` keeps the sweeps apart — the plate
        configuration's tag and, when there is more than one stage range, `_r1`,
        `_r2`, ... — and a shared `stamp` keeps one run's files together:

            20261113_142530.counter_scan_6_19mm_r2.csv
        """
        if self.scanner is None or not self.scanner.has_data():
            return ""
        try:
            os.makedirs(save_dir, exist_ok=True)
        except Exception as e:  # noqa: BLE001
            self.sig_saved.emit(f"cannot create folder: {e}")
            return ""

        stamp = stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = os.path.join(save_dir, f"{stamp}.{name}{suffix}")
        data = self.scanner.as_dict()
        meta = dict(self.scanner.metadata)
        meta["stage"] = self.stage_panel.stage.describe()
        meta["saved_at"] = stamp
        if self._extra_meta:
            meta.update(self._extra_meta)

        try:
            with open(stem + ".csv", "w", newline="") as f:
                writer = csv.writer(f)
                columns = ["position_mm", "target_mm", "value", "error",
                           "reads", "time_s"]
                arrays = [data["positions_mm"], data["targets_mm"], data["values"],
                          data["errors"], data["reads"], data["timestamps_s"]]
                if "x" in data:
                    columns += ["x", "y", "r"]
                    arrays += [data["x"], data["y"], data["r"]]
                else:
                    # `r` repeats `value`. The offline analysis in
                    # PhD/Python/CUNY reads the `r` column of every scan this
                    # app writes (read_csv_lia), and a counter scan has no
                    # quadratures to put there -- so the magnitude goes in
                    # under both names and those scripts keep working
                    # unchanged on counter data.
                    columns += ["r"]
                    arrays += [data["values"]]
                writer.writerow(columns)
                writer.writerows(zip(*arrays))
            np.savez(stem + ".npz", **{k: v for k, v in data.items() if v is not None},
                     metadata=json.dumps(meta))
            with open(stem + ".json", "w") as f:
                json.dump(meta, f, indent=2, default=str)
        except Exception as e:  # noqa: BLE001
            self.sig_saved.emit(f"save error: {e}")
            return ""

        self.sig_saved.emit(f"saved {os.path.basename(stem)}.csv/.npz/.json")
        return stem

    # -- persistence ---------------------------------------------------------
    def _persisted(self) -> dict:
        d = {"dwell": self.spin_dwell}
        # Range 1 keeps the original keys, so a setup saved before ranges
        # existed still comes back.
        for i, row in enumerate(self.range_rows):
            pre = "" if i == 0 else f"range{i}_"
            d[f"{pre}start"] = row["start"]
            d[f"{pre}stop"] = row["stop"]
            d[f"{pre}steps"] = row["steps"]
        for i in range(N_PLATES):
            d[f"plate{i}_out"] = self.spin_plate_out[i]
            d[f"plate{i}_in"] = self.spin_plate_in[i]
        return d

    def _restore_settings(self) -> None:
        s = self._settings
        try:
            n_ranges = int(s.value("n_ranges", 1))
        except (TypeError, ValueError):
            n_ranges = 1
        while len(self.range_rows) < max(1, min(n_ranges, MAX_RANGES)):
            self._add_range()          # values come from the loop below
        for key, widget in self._persisted().items():
            val = s.value(key, None)
            if val is None:
                continue
            cast = int if isinstance(widget, QSpinBox) else float
            try:
                widget.setValue(cast(val))
            except (TypeError, ValueError):
                pass
        for key, widget in (("save_dir", self.edit_save_dir),
                            ("filename", self.edit_filename)):
            val = s.value(key, None)
            if val:
                widget.setText(str(val))
        boxes = [("record_xyr", self.chk_xyr),
                 ("return_to_start", self.chk_return),
                 ("autosave", self.chk_autosave),
                 ("use_plates", self.chk_use_plates)]
        boxes += [(f"cfg{k}_on", chk) for k, chk in enumerate(self.chk_cfg)]
        for key, box in boxes:
            val = s.value(key, None)
            if val is not None:
                box.setChecked(str(val).lower() in ("true", "1"))

    def _save_settings(self, *_a) -> None:
        if self._restoring:
            return
        s = self._settings
        s.setValue("n_ranges", len(self.range_rows))
        for key, widget in self._persisted().items():
            s.setValue(key, widget.value())
        s.setValue("save_dir", self.edit_save_dir.text())
        s.setValue("filename", self.edit_filename.text())
        s.setValue("record_xyr", self.chk_xyr.isChecked())
        s.setValue("return_to_start", self.chk_return.isChecked())
        s.setValue("autosave", self.chk_autosave.isChecked())
        s.setValue("use_plates", self.chk_use_plates.isChecked())
        for k, chk in enumerate(self.chk_cfg):
            s.setValue(f"cfg{k}_on", chk.isChecked())
        # Write through now rather than waiting for Qt to flush at exit, so a
        # crash mid-measurement does not lose the scan setup.
        s.sync()


def _fmt_duration(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{int(seconds // 60)} min {int(seconds % 60)} s"
    return f"{int(seconds // 3600)} h {int((seconds % 3600) // 60)} min"
