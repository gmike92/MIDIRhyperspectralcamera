"""Plate stages panel: three identical Thorlabs motors, connected at once.

Three MTS50-Z8 stages, each on its own KDC101. Identical controllers are told
apart ONLY by serial number, so every motor has its own serial field and is
pinned to it on connect. When a serial is left empty the driver auto-picks the
first free Thorlabs device, with the other motors' serials (and anything already
open) excluded -- so two motors can never end up driving the same controller.

Serials are remembered per PC in QSettings, so they only have to be typed once.
**Connect all** opens the three in sequence on one worker thread; each motor can
also be connected, homed, moved and jogged on its own.

Blocking operations run off the GUI thread through `DeviceController`, and the
positions are polled on a 500 ms timer that `freeze()` stops for the duration of
a scan -- the plates must not move while a scan is being recorded.
"""
from __future__ import annotations

import threading

from PyQt6 import QtCore
from PyQt6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QVBoxLayout, QWidget,
)

from instruments.kinesis_stage import DEFAULT_STAGE, KinesisStage
from ui.device_controller import DeviceController

#: (label, first-run default serial) per motor. The serial typed in the panel is
#: remembered per PC, so these defaults only matter on a fresh machine. Empty
#: means "first free Thorlabs device".
PLATE_MOTORS = [
    ("Plate 1", ""),
    ("Plate 2", ""),
    ("Plate 3", ""),
]

#: Actuator assigned to each KDC101 (sets counts/mm and the travel range).
PLATE_STAGE_NAME = DEFAULT_STAGE          # MTS50-Z8

#: Other Thorlabs K-Cubes on this PC that this app must never auto-pick.
OTHER_KINESIS_SERIALS: list[str] = []


class PlateStagesPanel(QWidget):
    """Connection + manual control for the three plate motors."""

    sig_status = QtCore.pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._settings = QtCore.QSettings("MIR_CAMERA", "PlateStages")
        self.motors = [
            KinesisStage(serial=self._load_serial(i, default) or None,
                         stage_name=PLATE_STAGE_NAME, name=label)
            for i, (label, default) in enumerate(PLATE_MOTORS)]
        self.ctls = [
            DeviceController(m, lambda d: f"{d.get_position_mm():.4f} mm")
            for m in self.motors]

        self._w: list[dict] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.all_group = self._build_all_group()
        layout.addWidget(self.all_group)
        self.motor_groups = [self._build_motor_group(i)
                             for i in range(len(self.motors))]
        for g in self.motor_groups:
            layout.addWidget(g)
        layout.addStretch(1)

        # Mirror every panel-level message into the group's own label as well
        # as out to the window (queued, so _run_all's worker thread is safe).
        self.sig_status.connect(self.lbl_all.setText)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(500)

    # -- all three at once ---------------------------------------------------
    def _build_all_group(self) -> QGroupBox:
        g = QGroupBox("Plate stages (3 × Thorlabs KDC101)")
        v = QVBoxLayout(g)

        self.chk_sim_all = QCheckBox("Simulate (no hardware)")
        self.chk_sim_all.setChecked(True)
        self.chk_sim_all.setToolTip(
            "Applies to every motor. Each group below follows this box.")
        self.chk_sim_all.toggled.connect(self._on_sim_all)
        v.addWidget(self.chk_sim_all)

        row = QHBoxLayout()
        self.btn_connect_all = QPushButton("Connect all")
        self.btn_connect_all.clicked.connect(self._connect_all)
        self.btn_home_all = QPushButton("Home all")
        self.btn_home_all.setToolTip(
            "Home every connected motor. Each must be homed before it will "
            "accept a move.")
        self.btn_home_all.clicked.connect(self._home_all)
        row.addWidget(self.btn_connect_all)
        row.addWidget(self.btn_home_all)
        v.addLayout(row)

        self.btn_stop_all = QPushButton("Stop all")
        self.btn_stop_all.clicked.connect(self._stop_all)
        v.addWidget(self.btn_stop_all)

        self.lbl_all = QLabel("offline")
        self.lbl_all.setStyleSheet("color:#888; font-size:11px;")
        self.lbl_all.setWordWrap(True)
        v.addWidget(self.lbl_all)
        return g

    def _on_sim_all(self, on: bool) -> None:
        for w in self._w:
            w["sim"].setChecked(on)

    def _busy(self) -> bool:
        return any(c.busy for c in self.ctls)

    def _connect_all(self) -> None:
        """Open (or close) all three on ONE worker thread.

        Sequential rather than parallel on purpose: the Kinesis device list is
        global, so two simultaneous auto-picks could race for the same
        controller. Opening in order lets each exclude the ones already taken.
        """
        if self._busy():
            self._set_all_status("busy")
            return
        if all(m.is_connected for m in self.motors):
            self._run_all(lambda i: self.motors[i].disconnect(), "disconnected all")
            return
        sim = self.chk_sim_all.isChecked()
        serials = [self._serial(i) for i in range(len(self.motors))]
        for i in range(len(self.motors)):
            self._save_serial(i)

        def _one(i: int) -> None:
            drv = self.motors[i]
            if drv.is_connected:
                return
            serial = serials[i] or None
            drv.preferred_serial = serial
            exclude = [s for j, s in enumerate(serials) if j != i and s]
            exclude += [m.serial for m in self.motors
                        if m.is_connected and m is not drv and m.serial]
            exclude += list(OTHER_KINESIS_SERIALS)
            if not drv.connect(serial=serial, simulate=sim, exclude=exclude):
                raise RuntimeError(drv.last_error or "connect failed")

        self._run_all(_one, None)

    def _home_all(self) -> None:
        if self._busy():
            self._set_all_status("busy")
            return
        self._run_all(
            lambda i: self.motors[i].home() if self.motors[i].is_connected else None,
            "homed all")

    def _stop_all(self) -> None:
        for m in self.motors:
            try:
                if m.is_connected:
                    m.stop()
            except Exception as e:  # noqa: BLE001
                print(f"[PlateStages] stop warning: {e}")
        self._set_all_status("stop sent to all motors")

    def _run_all(self, fn, done_msg) -> None:
        """Apply `fn(i)` to each motor in order, on one background thread.

        The per-motor DeviceControllers are not used here (they would each want
        their own thread); instead the busy flags are raised manually so the
        whole panel greys out for the duration.
        """
        for c in self.ctls:
            c._busy = True
            c.busy_changed.emit(True)

        def _work():
            errors = []
            for i in range(len(self.motors)):
                try:
                    fn(i)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{self.motors[i].name}: {e}")
                    self.ctls[i].status.emit(f"error: {e}")
                else:
                    # Give each motor group its own line too, otherwise a
                    # panel-wide action leaves them all reading "offline".
                    m = self.motors[i]
                    self.ctls[i].status.emit(
                        (done_msg or "").replace(" all", "")
                        or (f"connected via {m.backend} (serial {m.serial})"
                            if m.is_connected else "offline"))
            for c in self.ctls:
                c._busy = False
                c.busy_changed.emit(False)
                c.poll()
            if errors:
                self.sig_status.emit(" | ".join(errors))
            elif done_msg:
                self.sig_status.emit(done_msg)
            else:
                self.sig_status.emit(", ".join(
                    f"{m.name}: {m.serial}" for m in self.motors if m.is_connected)
                    or "nothing connected")

        threading.Thread(target=_work, daemon=True).start()

    # -- one motor -----------------------------------------------------------
    def _build_motor_group(self, i: int) -> QGroupBox:
        drv, ctl = self.motors[i], self.ctls[i]
        g = QGroupBox(f"{drv.name} ({drv.stage_name})")
        grid = QGridLayout(g)
        w: dict = {}

        w["serial"] = QLineEdit(drv.preferred_serial or "")
        w["serial"].setPlaceholderText("KDC101 serial (empty = first free)")
        w["serial"].setToolTip(
            "Serial printed on this motor's KDC101. Three identical motors are "
            "told apart only by it.")
        w["serial"].editingFinished.connect(lambda i=i: self._save_serial(i))
        grid.addWidget(QLabel("Serial"), 0, 0)
        grid.addWidget(w["serial"], 0, 1, 1, 2)

        w["sim"] = QCheckBox("Simulate")
        w["sim"].setChecked(True)
        grid.addWidget(w["sim"], 1, 0, 1, 3)

        w["connect"] = QPushButton("Connect")
        w["connect"].clicked.connect(lambda _=False, i=i: self._connect(i))
        w["home"] = QPushButton("Home")
        w["home"].clicked.connect(lambda _=False, i=i: self._home(i))
        grid.addWidget(w["connect"], 2, 0, 1, 2)
        grid.addWidget(w["home"], 2, 2)

        w["pos"] = QLabel("-- mm")
        w["pos"].setStyleSheet("font-size:16px; font-weight:600;")
        grid.addWidget(w["pos"], 3, 0, 1, 3)

        w["goto"] = QDoubleSpinBox()
        w["goto"].setRange(0.0, drv.travel_mm)
        w["goto"].setDecimals(4)
        w["goto"].setSingleStep(0.1)
        w["goto"].setSuffix(" mm")
        w["goto"].setToolTip(f"Travel 0 … {drv.travel_mm:g} mm")
        w["go"] = QPushButton("Go")
        w["go"].clicked.connect(lambda _=False, i=i: self._goto(i))
        grid.addWidget(QLabel("Go to"), 4, 0)
        grid.addWidget(w["goto"], 4, 1)
        grid.addWidget(w["go"], 4, 2)

        w["step"] = QDoubleSpinBox()
        w["step"].setRange(0.0001, drv.travel_mm)
        w["step"].setDecimals(4)
        w["step"].setSingleStep(0.01)
        w["step"].setValue(0.1)
        w["step"].setSuffix(" mm")
        jog = QHBoxLayout()
        w["minus"] = QPushButton("−")
        w["minus"].setFixedWidth(32)
        w["minus"].clicked.connect(lambda _=False, i=i: self._jog(i, -1.0))
        w["plus"] = QPushButton("+")
        w["plus"].setFixedWidth(32)
        w["plus"].clicked.connect(lambda _=False, i=i: self._jog(i, +1.0))
        jog.addWidget(w["minus"])
        jog.addWidget(w["plus"])
        grid.addWidget(QLabel("Jog"), 5, 0)
        grid.addWidget(w["step"], 5, 1)
        grid.addLayout(jog, 5, 2)

        w["status"] = QLabel("offline")
        w["status"].setStyleSheet("color:#888; font-size:11px;")
        w["status"].setWordWrap(True)
        grid.addWidget(w["status"], 6, 0, 1, 3)

        self._w.append(w)
        ctl.reading.connect(w["pos"].setText)
        ctl.status.connect(w["status"].setText)
        ctl.busy_changed.connect(lambda *_, i=i: self._refresh(i))
        self._refresh(i)
        return g

    def _serial(self, i: int) -> str:
        return self._w[i]["serial"].text().strip()

    def _load_serial(self, i: int, default: str = "") -> str:
        return str(self._settings.value(f"motor{i}/serial", default, type=str)).strip()

    def _save_serial(self, i: int) -> None:
        self._settings.setValue(f"motor{i}/serial", self._serial(i))
        self._settings.sync()

    def _connect(self, i: int) -> None:
        drv, ctl, w = self.motors[i], self.ctls[i], self._w[i]
        if drv.is_connected:
            ctl.run(drv.disconnect, "disconnected")
            return
        sim = w["sim"].isChecked()
        serial = self._serial(i) or None
        drv.preferred_serial = serial
        self._save_serial(i)
        # Never let an auto-pick grab a controller another plate owns.
        exclude = [self._serial(j) for j in range(len(self.motors)) if j != i]
        exclude += [m.serial for m in self.motors
                    if m.is_connected and m is not drv and m.serial]
        exclude += list(OTHER_KINESIS_SERIALS)

        def _connect_one():
            if not drv.connect(serial=serial, simulate=sim, exclude=exclude):
                raise RuntimeError(drv.last_error or "connect failed")

        ctl.run(_connect_one,
                lambda: f"connected via {drv.backend} (serial {drv.serial})")

    def _home(self, i: int) -> None:
        drv, ctl = self.motors[i], self.ctls[i]
        ctl.run(drv.home, "homed")

    def _goto(self, i: int) -> None:
        drv, ctl, w = self.motors[i], self.ctls[i], self._w[i]
        target = w["goto"].value()

        def _move():
            if not drv.move_to_mm(target):
                raise RuntimeError("move refused (not homed or outside travel)")

        ctl.run(_move, f"moved to {target:.4f} mm")

    def _jog(self, i: int, sign: float) -> None:
        drv, ctl, w = self.motors[i], self.ctls[i], self._w[i]
        delta = sign * w["step"].value()

        def _move():
            if not drv.move_relative_mm(delta):
                raise RuntimeError("move refused (not homed or outside travel)")

        ctl.run(_move, f"jogged {delta:+.4f} mm")

    # -- state ---------------------------------------------------------------
    def _set_all_status(self, text: str) -> None:
        self.sig_status.emit(text)      # also lands in lbl_all, see __init__

    def _refresh(self, i: int) -> None:
        drv, ctl, w = self.motors[i], self.ctls[i], self._w[i]
        conn, busy = drv.is_connected, ctl.busy
        w["connect"].setText("Disconnect" if conn else "Connect")
        w["connect"].setEnabled(not busy)
        w["sim"].setEnabled(not conn and not busy)
        w["serial"].setEnabled(not conn and not busy)
        for key in ("home", "go", "minus", "plus", "goto", "step"):
            w[key].setEnabled(conn and not busy)
        if not conn:
            w["pos"].setText("-- mm")
        elif not drv.is_homed:
            w["pos"].setText(f"{drv.get_position_mm():.4f} mm (not homed)")

        any_busy = self._busy()
        n_conn = sum(1 for m in self.motors if m.is_connected)
        self.btn_connect_all.setText(
            "Disconnect all" if n_conn == len(self.motors) else "Connect all")
        self.btn_connect_all.setEnabled(not any_busy)
        self.btn_home_all.setEnabled(n_conn > 0 and not any_busy)
        self.btn_stop_all.setEnabled(n_conn > 0)
        self.chk_sim_all.setEnabled(n_conn == 0 and not any_busy)

    def positions_mm(self) -> dict:
        """{name: position} for the connected motors -- saved with a scan."""
        out = {}
        for m in self.motors:
            if m.is_connected:
                try:
                    out[m.name] = float(m.get_position_mm())
                except Exception:  # noqa: BLE001
                    pass
        return out

    def describe(self) -> str:
        """One line naming every connected motor and its serial."""
        parts = [f"{m.name}={m.serial}@{m.get_position_mm():.4f}mm"
                 for m in self.motors if m.is_connected]
        return "; ".join(parts) if parts else "no plate stages connected"

    def freeze(self, frozen: bool) -> None:
        """Pause polling and lock the controls while a scan is recording."""
        if frozen:
            self.timer.stop()
        else:
            self.timer.start(500)
        self.all_group.setEnabled(not frozen)
        for g in self.motor_groups:
            g.setEnabled(not frozen)

    def _poll(self) -> None:
        for c in self.ctls:
            c.poll()

    def shutdown(self) -> None:
        self.timer.stop()
        for m in self.motors:
            try:
                if m.is_connected:
                    m.disconnect()
            except Exception:  # noqa: BLE001
                pass
