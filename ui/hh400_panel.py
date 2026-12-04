"""HydraHarp 400 control panel -- the acquisition app's signal source.

It holds the connection, the discriminator and gate settings that matter for a
step scan, and the choice of which quantity the scan records (count rate,
gated counts, sync rate). On `LIA_mcs2` this panel's place is taken by
`ui/lockin_panel.py`, which drives an SR865A through the same surface.

The panel owns a `HydraHarpHH400` driver and a `DeviceController`; the main
window reads `panel.detector` for the scan and `panel.channel` for the quantity
to record. A monitor timer keeps a live reading flowing whenever the device is
connected and no scan is running -- that reading is what the main window's live
strip chart plots.

The live monitor deliberately reads only the free-running hardware rate meter,
never a gated acquisition: a gate would block the GUI thread for its whole
length and would compete with the scan for the device.
"""
from __future__ import annotations

from PyQt6 import QtCore
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from instruments.hydraharp_hh400 import (
    CFD_LEVEL_MAX_MV, CFD_LEVEL_MIN_MV, CFD_ZC_MAX_MV, CFD_ZC_MIN_MV,
    CHANNEL_OFFSET_MAX_PS, CHANNEL_OFFSET_MIN_PS, GATE_TIMES, HHMAXINPCHAN,
    HydraHarpHH400, channel_names, channel_unit, find_devices,
)
from ui.device_controller import DeviceController

#: Interface picker: label -> (driver interface key, address placeholder).
#: "Simulate" must stay LAST: the main window selects it by picking the last
#: entry when the app is started with --simulate.
INTERFACE_CHOICES = [
    ("HydraHarp 400 (USB)", "hh400", "0  (device index, or a serial number)"),
    ("Simulate (no hardware)", "sim", ""),
]

_OTHER_HINTS = {hint for _label, _key, hint in INTERFACE_CHOICES if hint}


def format_value(value: float, unit: str = "") -> str:
    """Readout for counter quantities: 1.234 Mcps, 48 231 counts.

    Same name and signature as the lock-in panel's formatter, because the main
    window formats every number it shows with it. Counts are whole numbers and
    are never given a metric prefix -- '12.3 kcounts' hides the one digit that
    says whether the statistics are any good.
    """
    if value is None or value != value:              # None or NaN
        return "--"
    if unit == "counts":
        # Thousands separated by a plain space: these strings also reach the
        # terminal, where a typographic one dies on a cp1252 console.
        return f"{value:,.0f} counts".replace(",", " ")
    if unit == "cps":
        magnitude = abs(value)
        for scale, prefix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
            if magnitude >= scale:
                return f"{value / scale:.4f} {prefix}cps"
        return f"{value:.1f} cps"
    if unit in ("", "deg") or value == 0:
        return f"{value:.4f} {unit}".strip()
    return f"{value:.4g} {unit}"


def _fmt_seconds(seconds: float) -> str:
    """1e-3 -> '1 ms' -- for the gate picker."""
    for scale, prefix in ((1.0, ""), (1e-3, "m"), (1e-6, "µ")):
        if seconds >= scale:
            return f"{seconds / scale:g} {prefix}s"
    return f"{seconds:g} s"


class HH400Panel(QWidget):
    """Connection + settings + live readout for the HydraHarp 400."""

    sig_status = QtCore.pyqtSignal(str)
    sig_reading = QtCore.pyqtSignal(float)      # latest monitor value

    def __init__(self) -> None:
        super().__init__()
        self.detector = HydraHarpHH400()
        self.ctl = DeviceController(self.detector)
        self.latest_value = float("nan")
        self._monitoring = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.connection_group = self._build_connection_group()
        self.settings_group = self._build_settings_group()
        self.reading_group = self._build_reading_group()
        for g in (self.connection_group, self.settings_group, self.reading_group):
            layout.addWidget(g)
        layout.addStretch()

        self.ctl.status.connect(self._set_status)
        self.ctl.busy_changed.connect(lambda *_: self._refresh())

        # Live readout poll at 5 Hz. Each tick is one cheap register read of a
        # meter the hardware updates every 100 ms.
        self.monitor_timer = QtCore.QTimer(self)
        self.monitor_timer.timeout.connect(self._poll_reading)
        self.monitor_timer.start(200)

        self._settings = QtCore.QSettings("MIR_CAMERA", "HH400Panel")
        self._restore_settings()
        self._refresh()

    # -- connection ----------------------------------------------------------
    def _build_connection_group(self) -> QGroupBox:
        g = QGroupBox("Photon counter (HydraHarp 400)")
        grid = QGridLayout(g)

        self.combo_interface = QComboBox()
        for label, _key, _hint in INTERFACE_CHOICES:
            self.combo_interface.addItem(label)
        self.combo_interface.setCurrentIndex(0)
        self.combo_interface.currentIndexChanged.connect(self._on_interface_changed)
        grid.addWidget(QLabel("Interface"), 0, 0)
        grid.addWidget(self.combo_interface, 0, 1)

        self.edit_address = QLineEdit("0")
        self.edit_address.setToolTip(
            "Device index 0-7, or a serial number. Blank takes the first "
            "HydraHarp this PC can open.")
        grid.addWidget(QLabel("Device"), 1, 0)
        grid.addWidget(self.edit_address, 1, 1)

        row = QHBoxLayout()
        self.btn_connect = QPushButton("Connect")
        self.btn_connect.clicked.connect(self._toggle_connect)
        self.btn_find = QPushButton("Find devices")
        self.btn_find.setToolTip("List the HydraHarps attached to this PC")
        self.btn_find.clicked.connect(self._find_devices)
        row.addWidget(self.btn_connect)
        row.addWidget(self.btn_find)
        grid.addLayout(row, 2, 0, 1, 2)

        self.lbl_status = QLabel("offline")
        self.lbl_status.setStyleSheet("color:#888; font-size:11px;")
        self.lbl_status.setWordWrap(True)
        grid.addWidget(self.lbl_status, 3, 0, 1, 2)
        return g

    def _on_interface_changed(self, index: int) -> None:
        _label, key, hint = INTERFACE_CHOICES[index]
        self.edit_address.setPlaceholderText(hint)
        self.edit_address.setEnabled(key != "sim")
        if key == "sim":
            self.edit_address.clear()
        elif not self.edit_address.text().strip():
            self.edit_address.setText("0")

    def _find_devices(self) -> None:
        try:
            found = find_devices()
        except OSError as e:            # the DLL itself is missing
            # Only the first line fits the status label; the rest lists every
            # path that was tried, which is what actually tells you where the
            # DLL is, so it goes to the console.
            print(e)
            self._set_status(str(e).splitlines()[0]
                             + "  (full search path printed to the console)")
            return
        if not found:
            self._set_status(
                "no HydraHarp found -- check USB and power, and close the "
                "HydraHarp software if it is holding the device")
            return
        self._set_status("found: " + ", ".join(f"#{i} S/N {s}" for i, s in found))
        self.combo_interface.setCurrentIndex(0)
        self.edit_address.setText(str(found[0][0]))

    def _toggle_connect(self) -> None:
        if self.detector.is_connected:
            self.ctl.run(self.detector.disconnect, "disconnected")
            return
        key = INTERFACE_CHOICES[self.combo_interface.currentIndex()][1]
        address = self.edit_address.text().strip()
        self._save_settings()
        # Read the widgets HERE, on the GUI thread: the worker below must not
        # touch them.
        self._push_settings_to_driver()

        def _connect():
            # Connecting initialises T2 mode and runs the device calibration,
            # which takes a few seconds -- hence the worker thread.
            if not self.detector.connect(key, address):
                raise RuntimeError(self.detector.last_error or "connection refused")
            self.detector.apply_settings()
            self.sig_status.emit(self.detector.identity)
            self._report_warnings()

        self.ctl.run(_connect)

    def _report_warnings(self) -> None:
        """Surface HHLib's own warnings (no sync, rate too high, ...)."""
        try:
            text = self.detector.warnings_text()
        except Exception:  # noqa: BLE001
            return
        if text:
            self.sig_status.emit("HydraHarp warning: "
                                 + " / ".join(text.split("\n"))[:300])

    # -- settings ------------------------------------------------------------
    def _build_settings_group(self) -> QGroupBox:
        g = QGroupBox("Counter")
        grid = QGridLayout(g)

        self.spin_input = QSpinBox()
        self.spin_input.setRange(0, HHMAXINPCHAN - 1)
        self.spin_input.setToolTip(
            "Which input the APD is plugged into, numbered 0-based as the API "
            "numbers them: the front-panel socket labelled 1 is channel 0.")
        self.spin_input.valueChanged.connect(self._apply_input_channel)
        grid.addWidget(QLabel("APD input channel"), 0, 0)
        grid.addWidget(self.spin_input, 0, 1)

        self.combo_tc = QComboBox()
        for gate in GATE_TIMES:
            self.combo_tc.addItem(_fmt_seconds(gate), gate)
        self.combo_tc.setCurrentIndex(GATE_TIMES.index(0.1))
        self.combo_tc.activated.connect(self._apply_gate)
        self.combo_tc.setToolTip(
            "Integration time of ONE reading. The scan averages as many of "
            "these as fit in its dwell time. The hardware rate meter is gated "
            "at 100 ms, so a shorter gate only shortens 'Counts'.")
        grid.addWidget(QLabel("Gate (integration)"), 1, 0)
        grid.addWidget(self.combo_tc, 1, 1)

        self.spin_cfd_level = QSpinBox()
        self.spin_cfd_level.setRange(CFD_LEVEL_MIN_MV, CFD_LEVEL_MAX_MV)
        self.spin_cfd_level.setSuffix(" mV")
        self.spin_cfd_level.setToolTip(
            "Discriminator threshold on the APD input: above the noise, below "
            "the pulse height. Too low counts noise, too high loses photons.")
        self.spin_cfd_level.editingFinished.connect(self._apply_cfd)
        grid.addWidget(QLabel("CFD level"), 2, 0)
        grid.addWidget(self.spin_cfd_level, 2, 1)

        self.spin_cfd_zc = QSpinBox()
        self.spin_cfd_zc.setRange(CFD_ZC_MIN_MV, CFD_ZC_MAX_MV)
        self.spin_cfd_zc.setSuffix(" mV")
        self.spin_cfd_zc.setToolTip("CFD zero-cross level; 10 mV is a good start.")
        self.spin_cfd_zc.editingFinished.connect(self._apply_cfd)
        grid.addWidget(QLabel("CFD zero cross"), 3, 0)
        grid.addWidget(self.spin_cfd_zc, 3, 1)

        self.spin_offset = QSpinBox()
        self.spin_offset.setRange(CHANNEL_OFFSET_MIN_PS, CHANNEL_OFFSET_MAX_PS)
        self.spin_offset.setSuffix(" ps")
        self.spin_offset.setToolTip(
            "Electrical delay on the input, like a cable length. Irrelevant "
            "for plain counting; it matters only if a sync is ever used.")
        self.spin_offset.editingFinished.connect(self._apply_cfd)
        grid.addWidget(QLabel("Input offset"), 4, 0)
        grid.addWidget(self.spin_offset, 4, 1)

        row = QHBoxLayout()
        self.btn_calibrate = QPushButton("Calibrate")
        self.btn_calibrate.setToolTip(
            "Re-run the device calibration (a few seconds). The manual asks "
            "for it after warm-up; the app also does it on connect.")
        self.btn_calibrate.clicked.connect(
            lambda: self.ctl.run(self.detector.calibrate, "calibrated"))
        self.btn_apply = QPushButton("Apply to device")
        self.btn_apply.clicked.connect(self._apply_all)
        row.addWidget(self.btn_calibrate)
        row.addWidget(self.btn_apply)
        grid.addLayout(row, 5, 0, 1, 2)
        return g

    def _push_settings_to_driver(self) -> None:
        """Copy the widget values onto the driver (no device access)."""
        d = self.detector
        d.input_channel = self.spin_input.value()
        d.gate_s = float(self.combo_tc.currentData() or 0.1)
        d.cfd_level_mv = self.spin_cfd_level.value()
        d.cfd_zerocross_mv = self.spin_cfd_zc.value()
        d.channel_offset_ps = self.spin_offset.value()

    def _apply_all(self) -> None:
        self._push_settings_to_driver()
        self._save_settings()
        if not self.detector.is_connected:
            return                  # offline: the widgets just remember
        self.ctl.run(self.detector.apply_settings, "settings applied")

    def _apply_input_channel(self, *_a) -> None:
        self.detector.input_channel = self.spin_input.value()
        self._save_settings()

    def _apply_gate(self, *_a) -> None:
        gate = float(self.combo_tc.currentData() or 0.1)
        self.detector.gate_s = gate
        self._save_settings()
        self.sig_status.emit(f"gate {_fmt_seconds(gate)} per reading")

    def _apply_cfd(self) -> None:
        self._apply_all()

    # -- live reading --------------------------------------------------------
    def _build_reading_group(self) -> QGroupBox:
        g = QGroupBox("Reading")
        grid = QGridLayout(g)

        self.combo_channel = QComboBox()
        for name in channel_names():
            self.combo_channel.addItem(name)
        self.combo_channel.setCurrentText("Count rate")
        self.combo_channel.currentTextChanged.connect(self._on_channel_changed)
        self.combo_channel.setToolTip(
            "What the scan records at each position.\n"
            "Count rate: the hardware meter, averaged over the gate (cps).\n"
            "Counts: photons inside an exact gate, from a T2 acquisition.\n"
            "Sync rate: the sync input meter, for diagnostics.")
        grid.addWidget(QLabel("Record"), 0, 0)
        grid.addWidget(self.combo_channel, 0, 1)

        self.lbl_value = QLabel("--")
        self.lbl_value.setStyleSheet("font-size:20px; font-weight:600;")
        grid.addWidget(self.lbl_value, 1, 0, 1, 2)

        self.lbl_rate = QLabel("--")
        grid.addWidget(QLabel("Input rate"), 2, 0)
        grid.addWidget(self.lbl_rate, 2, 1)

        self.lbl_sync = QLabel("--")
        grid.addWidget(QLabel("Sync rate"), 3, 0)
        grid.addWidget(self.lbl_sync, 3, 1)

        self.chk_monitor = QCheckBox("Live monitor")
        self.chk_monitor.setChecked(True)
        self.chk_monitor.setToolTip(
            "Poll the rate meter at 5 Hz and plot it against time. "
            "Automatically paused while a scan is running.")
        self.chk_monitor.toggled.connect(self._on_monitor_toggled)
        grid.addWidget(self.chk_monitor, 4, 0, 1, 2)
        return g

    def _on_channel_changed(self, _name: str) -> None:
        self._save_settings()
        self.sig_status.emit(f"recording: {self.channel}")

    def _on_monitor_toggled(self, on: bool) -> None:
        self._monitoring = on
        if not on:
            self.lbl_value.setText("--")

    @property
    def channel(self) -> str:
        return self.combo_channel.currentText()

    @property
    def channel_unit(self) -> str:
        return channel_unit(self.channel)

    def set_monitor_enabled(self, on: bool) -> None:
        """The main window pauses monitoring for the duration of a scan, so the
        scan thread has the device to itself."""
        self._monitoring = bool(on) and self.chk_monitor.isChecked()

    def _poll_reading(self) -> None:
        if not (self._monitoring and self.detector.is_connected) or self.ctl.busy:
            return
        try:
            # `fresh=False`: take whatever the meter holds instead of waiting
            # out its 100 ms gate, which would stall the GUI thread. The timer
            # is slower than the gate, so consecutive ticks see new values.
            rate = self.detector.count_rate(fresh=False)
            sync = self.detector.sync_rate()
        except Exception as e:  # noqa: BLE001
            self._set_status(f"read error: {e}")
            return
        self.lbl_rate.setText(format_value(rate, "cps"))
        self.lbl_sync.setText(format_value(sync, "cps"))
        # The strip chart follows the chosen channel. For "Counts" that is the
        # number of photons the present rate WOULD give in one gate -- the
        # monitor never runs a gated acquisition of its own.
        if self.channel == "Counts":
            value = rate * float(self.detector.gate_s)
        elif self.channel == "Sync rate":
            value = sync
        else:
            value = rate
        self.latest_value = value
        self.lbl_value.setText(format_value(value, self.channel_unit))
        self.sig_reading.emit(value)

    # -- state ---------------------------------------------------------------
    def _set_status(self, text: str) -> None:
        self.lbl_status.setText(text)
        self.sig_status.emit(text)

    def _refresh(self) -> None:
        conn = self.detector.is_connected
        busy = self.ctl.busy
        self.btn_connect.setText("Disconnect" if conn else "Connect")
        self.btn_connect.setEnabled(not busy)
        self.combo_interface.setEnabled(not conn and not busy)
        self.edit_address.setEnabled(
            not conn and not busy
            and INTERFACE_CHOICES[self.combo_interface.currentIndex()][1] != "sim")
        self.btn_find.setEnabled(not conn and not busy)
        for w in (self.btn_calibrate, self.btn_apply):
            w.setEnabled(conn and not busy)
        if not conn:
            self.lbl_value.setText("--")
            self.lbl_rate.setText("--")
            self.lbl_sync.setText("--")

    def freeze(self, frozen: bool) -> None:
        """Lock the panel while a scan drives the device from its own thread."""
        self.connection_group.setEnabled(not frozen)
        self.settings_group.setEnabled(not frozen)
        self.combo_channel.setEnabled(not frozen)
        self.set_monitor_enabled(not frozen)

    def shutdown(self) -> None:
        self.monitor_timer.stop()
        try:
            if self.detector.is_connected:
                self.detector.disconnect()
        except Exception:  # noqa: BLE001
            pass

    # -- persistence ---------------------------------------------------------
    def _restore_settings(self) -> None:
        s = self._settings
        idx = s.value("interface", None)
        if idx is not None:
            try:
                self.combo_interface.setCurrentIndex(int(idx))
            except (TypeError, ValueError):
                pass
        addr = s.value("address", None)
        if addr is not None:
            self.edit_address.setText(str(addr))
        chan = s.value("channel", None)
        if chan and self.combo_channel.findText(str(chan)) >= 0:
            self.combo_channel.setCurrentText(str(chan))
        gate = s.value("gate", None)
        if gate is not None:
            try:
                if float(gate) in GATE_TIMES:
                    self.combo_tc.setCurrentIndex(GATE_TIMES.index(float(gate)))
            except (TypeError, ValueError):
                pass
        for key, spin, default in (("input", self.spin_input, 0),
                                   ("cfd_level", self.spin_cfd_level, 50),
                                   ("cfd_zc", self.spin_cfd_zc, 10),
                                   ("offset", self.spin_offset, 0)):
            try:
                spin.setValue(int(s.value(key, default)))
            except (TypeError, ValueError):
                spin.setValue(default)
        self._on_interface_changed(self.combo_interface.currentIndex())
        self._push_settings_to_driver()

    def _save_settings(self) -> None:
        s = self._settings
        s.setValue("interface", self.combo_interface.currentIndex())
        s.setValue("address", self.edit_address.text())
        s.setValue("channel", self.combo_channel.currentText())
        s.setValue("gate", self.combo_tc.currentData())
        s.setValue("input", self.spin_input.value())
        s.setValue("cfd_level", self.spin_cfd_level.value())
        s.setValue("cfd_zc", self.spin_cfd_zc.value())
        s.setValue("offset", self.spin_offset.value())
