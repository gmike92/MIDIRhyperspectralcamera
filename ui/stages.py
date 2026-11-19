"""Stage control panels for the GUI: Thorlabs plate motors + TWINS (SmarAct).

Connect and manual jog/move for every stage. Blocking operations (connect,
home, move) run in background threads so the UI never freezes; position is
polled on a timer. A "Simulate" checkbox lets you exercise the controls with
no hardware (default ON until the stages are wired up).

Thorlabs motors: THREE identical MTS50-Z8 stages, each on its own KDC101,
driven by `PlateStagesPanel` (ui/plate_stages_panel.py) -- the SAME panel as
the lock-in app (main_lockin.py, branch LIA_mcs2): one serial field per motor,
remembered per PC; Connect all / Home all / Stop all on one worker thread;
per-motor connect, home, go-to and jog. Its driver is
`instruments/kinesis_stage.py` (also from the lock-in app): a port lock keeps
the 500 ms position poll from interleaving with a blocking home / move, and a
failed connect reports its reason in the status line (`last_error`).

`StagesPanel` composes that panel with the TWINS group and exposes what the
rest of the app expects: ``motors`` (the three KinesisStage drivers, in order),
``thorlabs_group`` (the widget for the tab), ``twins`` / ``twins_ctl`` /
``twins_group``, ``freeze()`` and ``shutdown()``.

The actual TWINS interferogram scan (sweep stage + read camera ROI -> spectrum)
lives in its own panel; this one covers the connections + manual control.
"""
from __future__ import annotations

import threading

from PyQt6 import QtCore
from PyQt6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QGroupBox, QHBoxLayout, QLabel, QPushButton,
    QVBoxLayout, QWidget,
)

from instruments.twins_stage import TwinsStage, TRAVEL_MIN_MM, TRAVEL_MAX_MM
from ui.plate_stages_panel import PlateStagesPanel


class StageController(QtCore.QObject):
    """Wraps a stage driver; runs blocking ops on a thread, emits updates.
    (Used for the TWINS stage; the plate motors use ui/device_controller.py.)"""

    status = QtCore.pyqtSignal(str)
    position = QtCore.pyqtSignal(str)
    busy_changed = QtCore.pyqtSignal(bool)

    def __init__(self, driver, fmt) -> None:
        super().__init__()
        self.driver = driver
        self._fmt = fmt
        self._busy = False

    @property
    def busy(self) -> bool:
        return self._busy

    def run(self, fn, done_msg="") -> None:
        """Run ``fn`` on a worker thread. ``done_msg`` is a string or a callable
        evaluated after ``fn`` succeeds (so it can report e.g. the serial)."""
        if self._busy:
            return
        self._busy = True
        self.busy_changed.emit(True)

        def _work():
            try:
                fn()
                msg = done_msg() if callable(done_msg) else done_msg
                if msg:
                    self.status.emit(msg)
            except Exception as e:  # noqa: BLE001
                self.status.emit(f"error: {e}")
            finally:
                self._busy = False
                self.busy_changed.emit(False)
                self._emit_pos()

        threading.Thread(target=_work, daemon=True).start()

    def poll(self) -> None:
        if not self._busy:
            self._emit_pos()

    def _emit_pos(self) -> None:
        try:
            if getattr(self.driver, "is_connected", False):
                self.position.emit(self._fmt(self.driver))
        except Exception:  # noqa: BLE001
            pass


class StagesPanel(QWidget):
    """Owns the plate-motor panel and the TWINS-stage driver, controller and
    position-poll timer. The control widgets (``thorlabs_group``,
    ``twins_group``) are exposed so they can be placed into separate tabs;
    this widget itself stays hidden and just keeps the timer/threads alive.
    """

    def __init__(self) -> None:
        super().__init__()
        # Three identical Thorlabs motors (MTS50-Z8 on KDC101), told apart by
        # serial number: the lock-in app's panel, used as is. It owns its own
        # drivers, DeviceControllers and 500 ms poll timer.
        self.plates = PlateStagesPanel()
        self.motors = self.plates.motors            # [KinesisStage] x 3, in order
        self.motor_ctls = self.plates.ctls          # [DeviceController] x 3
        self.thorlabs_group = self.plates           # the widget for the tab
        self.sig_status = self.plates.sig_status    # panel-level messages (window status bar)
        # Motor 1 doubles as the "delay" axis the Measure panel's Z-scan drives.
        self.delay = self.motors[0]
        self.delay_ctl = self.motor_ctls[0]

        self.twins = TwinsStage()
        self.twins_ctl = StageController(
            self.twins, lambda d: f"{d.get_position():.4f} mm")
        self.twins_group = self._build_twins_group()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(500)

    # -- TWINS (SmarAct) stage ----------------------------------------------
    def _build_twins_group(self) -> QGroupBox:
        g = QGroupBox("TWINS Stage (SmarAct)")
        v = QVBoxLayout(g)

        self.t_sim = QCheckBox("Simulate (no hardware)")
        self.t_sim.setChecked(True)
        v.addWidget(self.t_sim)

        row = QHBoxLayout()
        self.t_connect = QPushButton("Connect")
        self.t_connect.setToolTip("Open the controller as found: the wedge does not move.")
        self.t_connect.clicked.connect(self._twins_connect)
        self.t_reference = QPushButton("Find reference")
        self.t_reference.setToolTip(
            "The MCS2 sensor is incremental: absolute positions only mean "
            "something after referencing once per power-up. This MOVES the "
            "wedge; connecting never does.")
        self.t_reference.clicked.connect(
            lambda: self.twins_ctl.run(self._twins_find_reference, self._twins_state))
        row.addWidget(self.t_connect)
        row.addWidget(self.t_reference)
        v.addLayout(row)

        self.t_pos = QLabel("-- mm")
        self.t_pos.setStyleSheet("font-weight:600;")
        v.addWidget(self.t_pos)

        go = QHBoxLayout()
        go.addWidget(QLabel("Go to"))
        self.t_goto = QDoubleSpinBox()
        # Software travel limits (the controller enforces none) -- the wedge
        # coordinates can be negative, so never assume a 0 lower bound.
        self.t_goto.setRange(TRAVEL_MIN_MM, TRAVEL_MAX_MM)
        self.t_goto.setToolTip(f"Travel limits (instruments/twins_stage.py): "
                               f"{TRAVEL_MIN_MM} .. {TRAVEL_MAX_MM} mm")
        self.t_goto.setDecimals(3)
        self.t_goto.setValue(24.0)
        self.t_goto.setSuffix(" mm")
        go.addWidget(self.t_goto)
        self.t_go = QPushButton("Go")
        self.t_go.clicked.connect(
            lambda: self.twins_ctl.run(
                lambda: (self.twins.move_to(self.t_goto.value()),
                         self.twins.wait_for_stop()),
                f"moved to {self.t_goto.value():.3f} mm"))
        go.addWidget(self.t_go)
        v.addLayout(go)

        # Jog by +/- a step in micrometres (relative move).
        jog = QHBoxLayout()
        jog.addWidget(QLabel("Jog"))
        self.t_step = QDoubleSpinBox()
        self.t_step.setRange(0.1, 5000.0)
        self.t_step.setDecimals(1)
        self.t_step.setSingleStep(1.0)
        self.t_step.setValue(10.0)
        self.t_step.setSuffix(" µm")
        jog.addWidget(self.t_step)
        self.t_minus = QPushButton("−")
        self.t_minus.clicked.connect(lambda: self._twins_jog(-1.0))
        self.t_plus = QPushButton("+")
        self.t_plus.clicked.connect(lambda: self._twins_jog(+1.0))
        jog.addWidget(self.t_minus)
        jog.addWidget(self.t_plus)
        v.addLayout(jog)

        self.t_status = QLabel("offline")
        self.t_status.setStyleSheet("color:#888; font-size:11px;")
        self.t_status.setWordWrap(True)
        v.addWidget(self.t_status)

        self.twins_ctl.position.connect(self.t_pos.setText)
        self.twins_ctl.status.connect(self.t_status.setText)
        self.twins_ctl.busy_changed.connect(lambda *_: self._refresh_twins())
        self._refresh_twins()
        return g

    def _twins_connect(self) -> None:
        if self.twins.is_connected:
            # Leave the wedge where it is on disconnect (no move to SAFE).
            self.twins_ctl.run(lambda: self.twins.disconnect(safe=False), "disconnected")
        else:
            # Open the controller as found: no referencing, no park move (as in
            # the Smaract_thorcam.py script). The status line says whether the
            # axis already holds a reference; "Find reference" is the only
            # button that moves it for that.
            sim = self.t_sim.isChecked()

            def _connect():
                if not self.twins.connect(simulate=sim, reference=False, home=False):
                    raise RuntimeError("no MCS2 device found -- see console")

            self.twins_ctl.run(_connect, self._twins_state)

    def _twins_find_reference(self) -> None:
        if not self.twins.find_reference():
            raise RuntimeError("referencing failed -- see console")

    def _twins_state(self) -> str:
        """Status line after connect / reference: the reference state matters
        because absolute positions (scan ranges) are only valid once referenced."""
        if not self.twins.is_connected:
            return "offline"
        return ("connected, referenced" if self.twins.is_referenced()
                else "connected, NOT referenced -- positions are relative to the "
                     "power-up point; use Find reference for absolute positions")

    def _twins_jog(self, sign: float) -> None:
        # micrometres -> mm; refresh the cached position first so the relative
        # move is taken from the stage's actual current position.
        dmm = sign * self.t_step.value() / 1000.0
        self.twins_ctl.run(
            lambda: (self.twins.get_position(),
                     self.twins.move_by(dmm),
                     self.twins.wait_for_stop()),
            f"jogged {sign * self.t_step.value():+.1f} µm")

    def _refresh_twins(self) -> None:
        conn = self.twins.is_connected
        busy = self.twins_ctl.busy
        self.t_connect.setText("Disconnect" if conn else "Connect")
        self.t_connect.setEnabled(not busy)
        self.t_sim.setEnabled(not conn and not busy)
        for w in (self.t_go, self.t_goto, self.t_step, self.t_minus, self.t_plus,
                  self.t_reference):
            w.setEnabled(conn and not busy)
        if not conn:
            self.t_pos.setText("-- mm")

    def _poll(self) -> None:
        # The plate motors are polled by PlateStagesPanel's own timer.
        self.twins_ctl.poll()

    def freeze(self, frozen: bool) -> None:
        """Pause position polling and lock the manual controls during a Measure
        scan that drives the stages from its own thread (avoids DLL contention).
        The plates must not move while a scan is being recorded."""
        if frozen:
            self.timer.stop()
        else:
            self.timer.start(500)
        self.plates.freeze(frozen)
        self.twins_group.setEnabled(not frozen)

    def shutdown(self) -> None:
        self.timer.stop()
        self.plates.shutdown()
        try:
            if self.twins.is_connected:
                self.twins.disconnect(safe=False)      # the wedge stays put
        except Exception:  # noqa: BLE001
            pass
