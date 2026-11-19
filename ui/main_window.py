from __future__ import annotations

import os
import queue
import time
from datetime import datetime
from multiprocessing import shared_memory

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QLineEdit,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ui.stages import StagesPanel
from ui.twins_scan import TwinsScanPanel
from ui.measure_extended import MeasurePanel


class MainWindow(QMainWindow):
    def __init__(
        self,
        frame_queue,
        control_queue,
        initial_mode: str = "thorcam",
        shared_frame_name: str = "",
        shared_frame_shape: tuple[int, int] = (0, 0),
    ):
        super().__init__()
        self.frame_queue = frame_queue
        self.control_queue = control_queue
        self.current_mode = initial_mode
        self.shared_frame_shape = tuple(shared_frame_shape)
        self.shared_frame_handle = None
        self.shared_frame = None
        if shared_frame_name and len(self.shared_frame_shape) == 2:
            self.shared_frame_handle = shared_memory.SharedMemory(name=shared_frame_name)
            self.shared_frame = np.ndarray(self.shared_frame_shape, dtype=np.uint16, buffer=self.shared_frame_handle.buf)

        self.setWindowTitle("Hyperspectral Camera — Thorlabs ThorCam + TWINS (SmarAct MCS2)")
        self._fit_to_screen(1280, 820)

        self.background_frame = None
        self.use_bg_subtraction = False
        self._bg_capture_remaining = 0   # frames left to average into background
        self._bg_accum = None            # accumulator during capture
        self.bg_average_frames = 16      # frames averaged for a background
        self.latest_frame = None
        self.latest_status = {}        # most recent camera status (for metadata)
        self.last_display_frame = None
        self._display_levels = (0.0, 65535.0)   # frames are uint16 (Thorlabs: 10..16-bit data)
        self.profile_pixel = None  # (row, col) for X/Y profiles; None = center
        self.save_dir = r"C:\CAMERA"
        self.save_filename = "filename"
        self.auto_scale_display = False
        self.frame_count = 0
        self.analysis_frame_counter = 0
        self.last_fps_update = time.time()

        self._build_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_from_worker)
        self.timer.start(8)   # ~120 Hz display poll to match the camera rate

    def _build_ui(self) -> None:
        pg.setConfigOptions(imageAxisOrder="row-major")

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        self.stages_panel = StagesPanel()

        controls_tabs = QTabWidget()
        # No maximum width: the splitter below lets the user widen this column,
        # so wide tabs (Measure) are reachable on a small screen.
        controls_tabs.setMinimumWidth(240)
        controls_tabs.addTab(self._make_tab([
            self._build_camera_group(),
            self._build_processing_group(),
            # NUC / BPR correction is IRC806-specific and has no Orca (DCAM)
            # equivalent, so the correction group is omitted for this build.
            # self._build_correction_group(),
            self._build_save_group(),
        ]), "Camera")
        # The lock-in app's plate-stages panel (three KDC101 motors); its
        # panel-level messages (connect all / errors) go to the status bar.
        controls_tabs.addTab(
            self._make_tab([self.stages_panel.thorlabs_group]), "Plate stages")
        self.stages_panel.sig_status.connect(
            lambda msg: self.statusBar().showMessage(msg, 8000))
        self.twins_scan_panel = TwinsScanPanel(
            self.stages_panel.twins_ctl,
            frame_source=lambda: self.latest_frame,
            roi_provider=self.get_measurement_roi,
            save_dir=os.path.join(self.save_dir, "twins"))
        controls_tabs.addTab(
            self._make_tab([self.stages_panel.twins_group, self.twins_scan_panel]),
            "TWINS")
        self.measure_panel = MeasurePanel(
            self.stages_panel,
            frame_source=lambda: self.latest_frame,
            bg_provider=lambda: (self.background_frame, self.use_bg_subtraction),
            # Save hyperspectral files into the SAME folder set in the camera Save group.
            save_dir_provider=lambda: self.save_dir_edit.text().strip() or self.save_dir,
            meta_provider=self._hyperspectral_metadata,
            save_dir=self.save_dir)
        controls_tabs.addTab(self._make_tab([self.measure_panel]), "Measure")
        # Draggable divider between the controls and the live view: grab the bar
        # and pull it right to read a panel that does not fit, left to give the
        # image more room. The viewer takes all the extra space on resize.
        self.controls_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.controls_splitter.addWidget(controls_tabs)

        viewer_panel = QWidget()
        viewer_column = QVBoxLayout(viewer_panel)
        viewer_column.setContentsMargins(0, 0, 0, 0)
        self.controls_splitter.addWidget(viewer_panel)
        self.controls_splitter.setStretchFactor(0, 0)
        self.controls_splitter.setStretchFactor(1, 1)
        self.controls_splitter.setChildrenCollapsible(False)
        self.controls_splitter.setHandleWidth(8)
        # Starting split as a fraction of the actual window width (which
        # _fit_to_screen may have shrunk), clamped so the controls are neither
        # unusably narrow on a laptop nor wasteful on a large monitor.
        ctrl_w = max(280, min(360, int(self.width() * 0.28)))
        self.controls_splitter.setSizes([ctrl_w, max(320, self.width() - ctrl_w)])
        root.addWidget(self.controls_splitter)

        title = QLabel("Camera Viewer")
        title.setStyleSheet("font-size: 20px; font-weight: 600;")
        viewer_column.addWidget(title)

        self.status_label = QLabel("Waiting for camera worker...")
        self.status_label.setWordWrap(True)
        viewer_column.addWidget(self.status_label)

        # Camera ROI (hardware subarray) is set from the live view: tick to show
        # the cyan box, drag it over the region, then "Apply ROI" so the camera
        # reads out ONLY that region. "Full frame" restores the whole sensor.
        roi_row = QHBoxLayout()
        self.roi_checkbox = QCheckBox("Show camera ROI (drag the box, then Apply)")
        self.roi_checkbox.toggled.connect(self.set_roi_visible)
        self.roi_bounds_label = QLabel("Camera ROI: full frame")
        self.roi_bounds_label.setStyleSheet("color:#888;")
        self.btn_apply_roi = QPushButton("Apply ROI")
        self.btn_apply_roi.setToolTip("Set the camera hardware subarray to the box")
        self.btn_apply_roi.clicked.connect(self.on_apply_roi)
        self.btn_full_frame = QPushButton("Full frame")
        self.btn_full_frame.setToolTip("Reset the camera to the full sensor")
        self.btn_full_frame.clicked.connect(self.on_full_frame)
        roi_row.addWidget(self.roi_checkbox)
        roi_row.addWidget(self.roi_bounds_label)
        roi_row.addStretch()
        roi_row.addWidget(self.btn_apply_roi)
        roi_row.addWidget(self.btn_full_frame)
        viewer_column.addLayout(roi_row)

        self.export_panel = QWidget()
        export_layout = QVBoxLayout(self.export_panel)
        export_layout.setContentsMargins(0, 0, 0, 0)
        export_layout.setSpacing(10)
        viewer_column.addWidget(self.export_panel, 1)

        # Temperature readout — sits just above the intensity (color) bar,
        # right-aligned. Updates every 5 min, or on demand via the Poll button.
        temp_row = QHBoxLayout()
        temp_row.addStretch()
        self.temp_value_label = QLabel("Sensor: -- °C")
        self.temp_value_label.setStyleSheet("font-weight: 600; font-size: 13px;")
        temp_row.addWidget(self.temp_value_label)
        self.btn_poll_temp = QPushButton("Poll")
        self.btn_poll_temp.setFixedWidth(50)
        self.btn_poll_temp.setToolTip("Read the camera temperature now")
        self.btn_poll_temp.clicked.connect(
            lambda: self.control_queue.put({"type": "read_temp"}))
        temp_row.addWidget(self.btn_poll_temp)
        temp_row.addSpacing(26)   # nudge over the colorbar
        export_layout.addLayout(temp_row, 0)

        self.viewer_widget = pg.GraphicsLayoutWidget()
        export_layout.addWidget(self.viewer_widget, 5)

        self.image_plot = self.viewer_widget.addPlot(row=0, col=0)
        self.image_plot.setAspectLocked(True)
        # Images are row-major with row 0 at the TOP; pyqtgraph's y-axis points
        # up by default (row 0 at bottom = upside-down). Invert Y so the display
        # matches sensor orientation (watermark upright, clicks map correctly).
        self.image_plot.invertY(True)
        self.image_plot.hideAxis("left")
        self.image_plot.hideAxis("bottom")
        self.image_plot.setMenuEnabled(False)
        self.image_item = pg.ImageItem()
        self.image_item.setAutoDownsample(True)
        self.image_plot.addItem(self.image_item)

        # Crosshair marking the pixel whose row/column drive the profile plots.
        cross_pen = pg.mkPen("#39ff14", width=1)
        self.v_line = pg.InfiniteLine(angle=90, movable=False, pen=cross_pen)
        self.h_line = pg.InfiniteLine(angle=0, movable=False, pen=cross_pen)
        self.image_plot.addItem(self.v_line, ignoreBounds=True)
        self.image_plot.addItem(self.h_line, ignoreBounds=True)

        # Draggable rectangular ROI for measurements (TWINS scan / hyperspectral).
        # Hidden until "Show camera ROI" is enabled; the box drives the hardware
        # subarray via on_apply_roi() (bounds read via _roi_box_bounds()).
        self.roi = pg.RectROI([260, 200], [120, 120],
                              pen=pg.mkPen("c", width=2))
        self.roi.addScaleHandle([1, 1], [0, 0])
        self.roi.addScaleHandle([0, 0], [1, 1])
        self.image_plot.addItem(self.roi)
        self.roi.setVisible(False)
        self.roi.sigRegionChanged.connect(self._update_roi_label)

        # Click the image to choose the profile pixel.
        self.viewer_widget.scene().sigMouseClicked.connect(self.on_image_clicked)

        self.color_map = self._make_color_map("inferno")
        self.color_bar = pg.ColorBarItem(
            values=(0.0, 65535.0),  # 16-bit default; overridden by display range
            colorMap=self.color_map,
            interactive=False,
            width=18,
        )
        self.color_bar.setLabel("right", "Counts")
        self.color_bar.setImageItem(self.image_item, insert_in=self.image_plot)

        plots = QHBoxLayout()
        export_layout.addLayout(plots, 1)

        self.x_profile_plot = pg.PlotWidget(title="Horizontal Profile")
        self._style_profile_plot(self.x_profile_plot)
        self.x_profile_curve = self.x_profile_plot.plot(pen=pg.mkPen("#d9485f", width=2))
        self.x_profile_plot.setMinimumHeight(210)
        self.x_profile_plot.setMaximumHeight(230)
        plots.addWidget(self.x_profile_plot, 1)

        self.y_profile_plot = pg.PlotWidget(title="Vertical Profile")
        self._style_profile_plot(self.y_profile_plot)
        self.y_profile_curve = self.y_profile_plot.plot(pen=pg.mkPen("#1c7ed6", width=2))
        self.y_profile_plot.setMinimumHeight(210)
        self.y_profile_plot.setMaximumHeight(230)
        plots.addWidget(self.y_profile_plot, 1)

        self.fps_label = QLabel("FPS: 0.0")
        self.statusBar().addPermanentWidget(self.fps_label)
        self.apply_color_map(self.color_map_combo.currentText())

    def _fit_to_screen(self, pref_w: int, pref_h: int) -> None:
        """Open at `pref_w` x `pref_h`, shrunk to fit whatever screen we are on.

        The app runs on several machines (lab PC, laptops) and the preferred size
        is larger than some of their screens -- without this the bottom of the
        window, including the controls' scrollbars and the status bar, lands
        off-screen where it cannot be reached. A margin is left for the taskbar
        and window frame, and the window is centred on the available area.
        """
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:                      # no display info: keep the default
            self.resize(pref_w, pref_h)
            return
        avail = screen.availableGeometry()      # excludes taskbar / docks
        w = min(pref_w, max(640, avail.width() - 40))
        h = min(pref_h, max(480, avail.height() - 80))
        self.resize(w, h)
        self.move(avail.x() + (avail.width() - w) // 2,
                  avail.y() + (avail.height() - h) // 3)

    def _make_tab(self, groups: list[QWidget]) -> QScrollArea:
        """Stack the given group widgets vertically inside a scrollable tab."""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)
        for widget in groups:
            layout.addWidget(widget)
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        # AsNeeded, not AlwaysOff: when the column is dragged narrower than a
        # panel's own minimum width, scrolling keeps the right-hand side of the
        # controls reachable instead of clipping it.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(container)
        return scroll

    def _build_camera_group(self) -> QGroupBox:
        group = QGroupBox("Camera")
        layout = QVBoxLayout(group)

        connect_button = QPushButton("Connect / Reconnect")
        connect_button.clicked.connect(self.connect_selected_mode)
        disconnect_button = QPushButton("Disconnect")
        disconnect_button.clicked.connect(self.disconnect_camera)
        start_button = QPushButton("Start")
        start_button.clicked.connect(lambda: self.control_queue.put({"type": "start"}))
        pause_button = QPushButton("Pause")
        pause_button.clicked.connect(lambda: self.control_queue.put({"type": "pause"}))
        link_buttons = QHBoxLayout()
        link_buttons.addWidget(connect_button)
        link_buttons.addWidget(disconnect_button)
        run_buttons = QHBoxLayout()
        run_buttons.addWidget(start_button)
        run_buttons.addWidget(pause_button)
        layout.addLayout(link_buttons)
        layout.addLayout(run_buttons)

        self.backend_label = QLabel("Backend: unknown")
        self.mode_label = QLabel("Requested mode: -")
        self.resolution_label = QLabel("Resolution: -")
        self.serial_label = QLabel("Serial: -")
        self.average_label = QLabel("Averaging: 1")
        self.exposure_status_label = QLabel("Exposure: - ms")
        for _w in (self.backend_label, self.mode_label, self.resolution_label,
                   self.serial_label, self.average_label, self.exposure_status_label):
            layout.addWidget(_w)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["thorcam", "orca", "irc806", "mock", "auto"])
        self.mode_combo.setCurrentText(self.current_mode)
        layout.addWidget(QLabel("Connection mode"))
        layout.addWidget(self.mode_combo)

        # Exposure time. The camera reports its own limits (status); the UI
        # spans 0.01..1000 ms. keyboardTracking(False) means a typed value is sent
        # to the camera only when the edit is FINISHED (Enter or focus leaves the
        # box), not on every keystroke -- typing "250" no longer walks the camera
        # through 2 ms, 25 ms, 250 ms. The arrows still apply immediately.
        self.integration_spin = QDoubleSpinBox()
        self.integration_spin.setDecimals(2)
        self.integration_spin.setRange(0.01, 1000.0)
        self.integration_spin.setSingleStep(1.0)
        self.integration_spin.setSuffix(" ms")
        self.integration_spin.setKeyboardTracking(False)
        self.integration_spin.setValue(10.0)
        self.integration_spin.valueChanged.connect(self.on_integration_spin_changed)
        layout.addWidget(QLabel("Exposure time"))
        layout.addWidget(self.integration_spin)

        self.average_spin = QSpinBox()
        self.average_spin.setRange(1, 256)
        self.average_spin.setValue(1)
        self.average_spin.valueChanged.connect(self.on_average_changed)
        layout.addWidget(QLabel("Averaging"))
        layout.addWidget(self.average_spin)

        # Hardware binning (1/2/4) -- combines sensor pixels on the camera.
        self.binning_combo = QComboBox()
        self.binning_combo.addItems(["1", "2", "4"])
        self.binning_combo.currentTextChanged.connect(self.on_binning_changed)
        bin_row = QHBoxLayout()
        bin_row.addWidget(QLabel("Binning"))
        bin_row.addWidget(self.binning_combo)
        bin_row.addStretch()
        layout.addLayout(bin_row)

        # (The camera ROI is set by dragging the box on the live image and
        #  clicking "Apply ROI" there -- see the viewer's ROI row.)

        return group

    def _build_processing_group(self) -> QGroupBox:
        group = QGroupBox("Processing")
        layout = QVBoxLayout(group)

        # --- Background removal: capture a reference (e.g. lens capped / beam
        #     blocked), then subtract it from the live image ---
        bg_row = QHBoxLayout()
        self.btn_capture_bg = QPushButton("Capture background")
        self.btn_capture_bg.clicked.connect(self.capture_background)
        self.btn_clear_bg = QPushButton("Clear")
        self.btn_clear_bg.clicked.connect(self.clear_background)
        bg_row.addWidget(self.btn_capture_bg)
        bg_row.addWidget(self.btn_clear_bg)
        layout.addLayout(bg_row)

        self.bg_checkbox = QCheckBox("Subtract background")
        self.bg_checkbox.toggled.connect(self.on_bg_toggled)
        layout.addWidget(self.bg_checkbox)

        self.bg_status_label = QLabel("Background: none")
        layout.addWidget(self.bg_status_label)

        self.color_map_combo = QComboBox()
        self.color_map_combo.addItems(
            ["inferno", "viridis", "magma", "turbo", "coolwarm", "grey"])
        self.color_map_combo.currentTextChanged.connect(self.apply_color_map)
        layout.addWidget(QLabel("Color map"))
        layout.addWidget(self.color_map_combo)

        self.auto_scale_checkbox = QCheckBox("Auto colorbar (scale to frame)")
        self.auto_scale_checkbox.setChecked(self.auto_scale_display)
        self.auto_scale_checkbox.toggled.connect(self.on_auto_scale_toggled)
        layout.addWidget(self.auto_scale_checkbox)

        # With background subtraction, floor the colorbar at 0 so zero is the
        # bottom of the bar (instead of a symmetric ±range with zero in the
        # middle). Uncheck for the symmetric diverging view.
        self.zero_floor_display = True
        self.zero_floor_checkbox = QCheckBox("Colorbar starts at 0 (subtraction)")
        self.zero_floor_checkbox.setChecked(self.zero_floor_display)
        self.zero_floor_checkbox.toggled.connect(self.on_zero_floor_toggled)
        layout.addWidget(self.zero_floor_checkbox)

        # Fixed display range (used when Auto colorbar is OFF)
        layout.addWidget(QLabel("Fixed colorbar range (counts)"))
        range_row = QHBoxLayout()
        self.display_min_spin = QDoubleSpinBox()
        self.display_min_spin.setDecimals(0)
        self.display_min_spin.setRange(-65535, 65535)   # negative floor allowed (subtraction)
        self.display_min_spin.setValue(0)
        self.display_min_spin.setPrefix("Min ")
        self.display_max_spin = QDoubleSpinBox()
        self.display_max_spin.setDecimals(0)
        self.display_max_spin.setRange(1, 65535)
        self.display_max_spin.setValue(65535)
        self.display_max_spin.setPrefix("Max ")
        self.display_min_spin.valueChanged.connect(self.on_display_range_changed)
        self.display_max_spin.valueChanged.connect(self.on_display_range_changed)
        range_row.addWidget(self.display_min_spin)
        range_row.addWidget(self.display_max_spin)
        layout.addLayout(range_row)
        # initial enabled state matches auto toggle (auto starts off -> manual on)
        self.display_min_spin.setEnabled(not self.auto_scale_display)
        self.display_max_spin.setEnabled(not self.auto_scale_display)

        return group

    def _build_correction_group(self) -> QGroupBox:
        group = QGroupBox("Image Correction (NUC / BPR)")
        layout = QVBoxLayout(group)

        # Load the factory NUC state file (loads NUC + matched params, then
        # switches the output to corrected). Easiest way to get NUC'd data.
        layout.addWidget(QLabel("NUC state file (on camera)"))
        self.state_file_edit = QLineEdit("93534-01_120Hz_1.2ms.xml")
        layout.addWidget(self.state_file_edit)
        self.btn_load_state = QPushButton("Load NUC state")
        self.btn_load_state.setMinimumHeight(32)
        self.btn_load_state.clicked.connect(self.on_load_state)
        layout.addWidget(self.btn_load_state)

        self.nuc_checkbox = QCheckBox("Apply NUC + BPR (corrected output)")
        self.nuc_checkbox.toggled.connect(
            lambda c: self.control_queue.put({"type": "set_correction", "value": bool(c)}))
        layout.addWidget(self.nuc_checkbox)

        self.bpr_checkbox = QCheckBox("Bad-pixel replacement")
        self.bpr_checkbox.toggled.connect(
            lambda c: self.control_queue.put({"type": "set_bpr", "value": bool(c)}))
        layout.addWidget(self.bpr_checkbox)

        slot_row = QHBoxLayout()
        slot_row.addWidget(QLabel("NUC slot"))
        self.nuc_slot_spin = QSpinBox()
        self.nuc_slot_spin.setRange(0, 11)
        self.nuc_slot_spin.valueChanged.connect(
            lambda v: self.control_queue.put({"type": "set_nuc_slot", "value": int(v)}))
        slot_row.addWidget(self.nuc_slot_spin)
        slot_row.addStretch()
        layout.addLayout(slot_row)

        note = QLabel("NUC needs a calibration file loaded in the active slot "
                      "(via WinIRC/IRComm). Raw output = both off.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#888; font-size:11px;")
        layout.addWidget(note)
        return group

    def on_load_state(self) -> None:
        fn = self.state_file_edit.text().strip()
        if not fn:
            return
        self.status_label.setText(f"Loading NUC state '{fn}' (a few seconds)...")
        self.control_queue.put({"type": "load_state", "value": fn})
        self.nuc_checkbox.blockSignals(True)   # corrected output will be on
        self.nuc_checkbox.setChecked(True)
        self.nuc_checkbox.blockSignals(False)

    def _build_save_group(self) -> QGroupBox:
        group = QGroupBox("Save Image")
        layout = QVBoxLayout(group)

        layout.addWidget(QLabel("Folder"))
        dir_row = QHBoxLayout()
        self.save_dir_edit = QLineEdit(self.save_dir)
        browse = QPushButton("Browse")
        browse.clicked.connect(self.browse_save_dir)
        dir_row.addWidget(self.save_dir_edit)
        dir_row.addWidget(browse)
        layout.addLayout(dir_row)

        layout.addWidget(QLabel("Filename"))
        self.filename_edit = QLineEdit(self.save_filename)
        layout.addWidget(self.filename_edit)

        self.btn_save_image = QPushButton("Save image")
        self.btn_save_image.clicked.connect(self.save_image)
        self.btn_save_image.setMinimumHeight(34)
        layout.addWidget(self.btn_save_image)

        self.save_status_label = QLabel("Saved as: <date>.<filename>")
        self.save_status_label.setWordWrap(True)
        layout.addWidget(self.save_status_label)

        return group

    def browse_save_dir(self) -> None:
        start = self.save_dir_edit.text().strip() or self.save_dir
        chosen = QFileDialog.getExistingDirectory(self, "Select save folder", start)
        if chosen:
            self.save_dir_edit.setText(chosen)

    def save_image(self) -> None:
        if self.latest_frame is None:
            QMessageBox.information(self, "No data", "No frame to save yet.")
            return
        save_dir = self.save_dir_edit.text().strip() or self.save_dir
        fname = self.filename_edit.text().strip() or self.save_filename
        try:
            os.makedirs(save_dir, exist_ok=True)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Folder error", f"Cannot create folder:\n{save_dir}\n{e}")
            return

        # Final name = <date>.<filename>  (date = YYYYMMDD_HHMMSS to avoid clashes)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"{stamp}.{fname}"
        raw = self.latest_frame
        if raw.dtype != np.uint16:
            raw16 = np.clip(raw, 0, 65535).astype(np.uint16)
        else:
            raw16 = raw
        saved = []

        # 16-bit TIFF (lossless raw data)
        try:
            import tifffile
            tiff_path = os.path.join(save_dir, base + ".tiff")
            tifffile.imwrite(tiff_path, raw16)
            saved.append(os.path.basename(tiff_path))
        except Exception as e:  # noqa: BLE001
            print(f"[save] TIFF failed: {e}")

        # Raw NumPy (for analysis)
        try:
            np.save(os.path.join(save_dir, base + ".npy"), raw)
            saved.append(base + ".npy")
        except Exception as e:  # noqa: BLE001
            print(f"[save] npy failed: {e}")

        # Colormapped PNG matching the current display (levels + colormap)
        try:
            disp = self.last_display_frame if self.last_display_frame is not None else raw
            lo, hi = self._display_levels
            lut = self.color_map.getLookupTable(0.0, 1.0, 256)
            argb, alpha = pg.makeARGB(np.asarray(disp), lut=lut, levels=(lo, hi))
            qimg = pg.makeQImage(argb, alpha, transpose=False)
            png_path = os.path.join(save_dir, base + ".png")
            qimg.save(png_path)
            saved.append(base + ".png")
        except Exception as e:  # noqa: BLE001
            print(f"[save] PNG failed: {e}")

        if saved:
            msg = f"Saved {base}.* to {save_dir}"
            self.save_status_label.setText(msg)
            self.statusBar().showMessage(msg, 4000)
        else:
            self.save_status_label.setText("Save FAILED (see console)")

    def _set_integration_value(self, integration_ms: float, *, emit: bool) -> None:
        integration_ms = float(np.clip(integration_ms, 0.01, 1000.0))

        # Don't echo the camera's value back into the box while it is being
        # typed in -- that would wipe a half-entered number before it is
        # committed. The camera's own exposure is shown by exposure_status_label.
        if (abs(self.integration_spin.value() - integration_ms) > 1e-6
                and not self.integration_spin.hasFocus()):
            self.integration_spin.blockSignals(True)
            self.integration_spin.setValue(integration_ms)
            self.integration_spin.blockSignals(False)

        if emit:
            self.control_queue.put({"type": "set_exposure", "value": integration_ms})

    def on_integration_spin_changed(self, value: float) -> None:
        self._set_integration_value(value, emit=True)

    def on_average_changed(self, value: int) -> None:
        self.control_queue.put({"type": "set_average", "value": int(value)})

    def on_binning_changed(self, text: str) -> None:
        try:
            binning = int(text)
        except (TypeError, ValueError):
            return
        self.control_queue.put({"type": "set_binning", "value": binning})

    def on_apply_roi(self) -> None:
        """Set the camera hardware subarray to the dragged box. The box is in the
        CURRENT delivered-frame pixels, which may already be a subarray at offset
        (roi_hpos, roi_vpos) and binned, so map it back to unbinned sensor px.

        The delivered frame is flipped top-to-bottom by the worker (the sensor's
        row 0 images the BOTTOM of the scene), so the box's rows must be mirrored
        back into sensor order before they mean anything to DCAM -- without that
        the camera crops the band mirrored about the frame's horizontal centre."""
        box = self._roi_box_bounds()
        if box is None:
            self.status_label.setText("Draw the ROI box on the image first (tick 'Show camera ROI').")
            return
        r0, r1, c0, c1 = box
        frame_h = int(self.latest_frame.shape[0])
        s = self.latest_status or {}
        binning = int(s.get("binning", 1) or 1)
        off_h = int(s.get("roi_hpos", 0) or 0)
        off_v = int(s.get("roi_vpos", 0) or 0)
        hsize = (c1 - c0) * binning
        vsize = (r1 - r0) * binning
        hpos = off_h + c0 * binning
        vpos = off_v + (frame_h - r1) * binning      # un-flip: display row -> sensor row
        self.control_queue.put({"type": "set_roi", "hsize": hsize, "vsize": vsize,
                                "hpos": hpos, "vpos": vpos})
        # The delivered frame becomes the ROI, so the box's old coords are stale:
        # hide it (re-tick to refine further).
        self.roi_checkbox.setChecked(False)

    def on_full_frame(self) -> None:
        self.control_queue.put({"type": "set_full_frame"})
        self.roi_checkbox.setChecked(False)

    def connect_selected_mode(self) -> None:
        self.current_mode = self.mode_combo.currentText()
        self.status_label.setText(f"Connecting using {self.current_mode} mode...")
        self.control_queue.put({"type": "connect", "mode": self.current_mode})

    def disconnect_camera(self) -> None:
        self.status_label.setText("Disconnecting camera...")
        self.control_queue.put({"type": "disconnect"})

    def capture_background(self, *_args) -> None:
        """Average the next N incoming frames into the background reference."""
        self._bg_accum = None
        self._bg_capture_remaining = max(1, int(self.bg_average_frames))
        self.bg_status_label.setText(
            f"Background: capturing ({self._bg_capture_remaining})...")

    def on_bg_toggled(self, checked: bool) -> None:
        self.use_bg_subtraction = checked
        if checked and self.background_frame is None:
            self.bg_status_label.setText("Background: none — click 'Capture background'")

    def clear_background(self, *_args) -> None:
        self.background_frame = None
        self._bg_accum = None
        self._bg_capture_remaining = 0
        self.bg_status_label.setText("Background: none")

    def on_auto_scale_toggled(self, checked: bool) -> None:
        self.auto_scale_display = checked
        self.display_min_spin.setEnabled(not checked)
        self.display_max_spin.setEnabled(not checked)
        self._refresh_color_levels()

    def on_zero_floor_toggled(self, checked: bool) -> None:
        self.zero_floor_display = checked
        self._refresh_color_levels()   # fixed mode applies now; auto applies next frame

    def on_display_range_changed(self, *_args) -> None:
        self._refresh_color_levels()

    def _refresh_color_levels(self) -> None:
        """Apply the fixed colorbar range immediately (auto updates per frame)."""
        if self.auto_scale_display:
            return
        lo = float(self.display_min_spin.value())
        hi = float(self.display_max_spin.value())
        if hi <= lo:
            hi = lo + 1.0
        self.color_bar.setLevels((lo, hi))

    def on_image_clicked(self, event) -> None:
        """Pick the pixel whose row/column drive the horizontal/vertical profiles."""
        if self.latest_frame is None:
            return
        scene_pos = event.scenePos()
        if not self.image_plot.sceneBoundingRect().contains(scene_pos):
            return
        image_pos = self.image_item.mapFromScene(scene_pos)
        col = int(np.floor(image_pos.x()))
        row = int(np.floor(image_pos.y()))
        height, width = self.latest_frame.shape
        if col < 0 or row < 0 or col >= width or row >= height:
            return
        self.profile_pixel = (row, col)
        self._update_crosshair()
        # refresh immediately so the profiles jump to the new pixel
        if self.latest_frame is not None:
            self._update_profiles(self.latest_frame)

    def _profile_rc(self, shape) -> tuple[int, int]:
        height, width = shape
        if self.profile_pixel is None:
            return height // 2, width // 2
        row, col = self.profile_pixel
        return int(np.clip(row, 0, height - 1)), int(np.clip(col, 0, width - 1))

    def _update_crosshair(self) -> None:
        if self.latest_frame is None:
            return
        row, col = self._profile_rc(self.latest_frame.shape)
        self.v_line.setPos(col + 0.5)
        self.h_line.setPos(row + 0.5)

    def set_roi_visible(self, visible: bool) -> None:
        self.roi.setVisible(visible)
        self._update_roi_label()

    def _update_roi_label(self) -> None:
        box = self._roi_box_bounds()
        if box is None:
            self.roi_bounds_label.setText("Camera ROI: full frame")
        else:
            r0, r1, c0, c1 = box
            self.roi_bounds_label.setText(
                f"Box: rows {r0}-{r1}, cols {c0}-{c1}  ({c1-c0}×{r1-r0} px) — Apply to set")

    def get_measurement_roi(self):
        """The measurement panels process the WHOLE delivered frame: the camera
        hardware ROI already restricts the field of view, so there is no separate
        software crop. Always None (= full delivered frame)."""
        return None

    def _roi_box_bounds(self):
        """The draggable box as (row0, row1, col0, col1) in CURRENT delivered-frame
        pixels, clamped to the frame, or None when the box is hidden / no frame."""
        if self.latest_frame is None or not self.roi.isVisible():
            return None
        try:
            st = self.roi.state
            x0 = max(0, int(st["pos"].x()))
            y0 = max(0, int(st["pos"].y()))
            rw = max(1, int(st["size"].x()))
            rh = max(1, int(st["size"].y()))
        except Exception:  # noqa: BLE001
            return None
        h, w = self.latest_frame.shape
        r0, r1 = min(y0, h - 1), min(y0 + rh, h)
        c0, c1 = min(x0, w - 1), min(x0 + rw, w)
        if r1 <= r0 or c1 <= c0:
            return None
        return (r0, r1, c0, c1)

    def _update_profiles(self, display_frame: np.ndarray) -> None:
        row, col = self._profile_rc(display_frame.shape)
        self.x_profile_curve.setData(display_frame[row, :])
        self.y_profile_curve.setData(display_frame[:, col])
        self.x_profile_plot.setTitle(f"Horizontal Profile (row {row})")
        self.y_profile_plot.setTitle(f"Vertical Profile (col {col})")

    def _style_profile_plot(self, plot: pg.PlotWidget) -> None:
        plot.setBackground("w")
        axis_pen = pg.mkPen("#666666", width=1)
        text_pen = "#333333"
        for axis_name in ("left", "bottom"):
            axis = plot.getAxis(axis_name)
            axis.setPen(axis_pen)
            axis.setTextPen(text_pen)
            axis.setStyle(tickLength=6)

    def _make_color_map(self, name: str) -> pg.ColorMap:
        gradients = {
            "inferno": [
                (0.0, (0, 0, 4, 255)),
                (0.35, (87, 15, 109, 255)),
                (0.7, (187, 55, 84, 255)),
                (1.0, (252, 255, 164, 255)),
            ],
            "viridis": [
                (0.0, (68, 1, 84, 255)),
                (0.35, (59, 82, 139, 255)),
                (0.7, (33, 145, 140, 255)),
                (1.0, (253, 231, 37, 255)),
            ],
            "magma": [
                (0.0, (0, 0, 4, 255)),
                (0.4, (81, 18, 123, 255)),
                (0.75, (182, 55, 121, 255)),
                (1.0, (252, 253, 191, 255)),
            ],
            "turbo": [
                (0.0, (48, 18, 59, 255)),
                (0.25, (33, 144, 241, 255)),
                (0.5, (124, 255, 121, 255)),
                (0.75, (250, 186, 57, 255)),
                (1.0, (122, 4, 3, 255)),
            ],
            "coolwarm": [   # diverging: blue -> white -> red (zero = white mid)
                (0.0, (59, 76, 192, 255)),
                (0.5, (221, 221, 221, 255)),
                (1.0, (180, 4, 38, 255)),
            ],
            "grey": [
                (0.0, (0, 0, 0, 255)),
                (1.0, (255, 255, 255, 255)),
            ],
        }
        ticks = gradients[name]
        return pg.ColorMap(pos=[tick[0] for tick in ticks], color=[tick[1] for tick in ticks])

    def apply_color_map(self, name: str) -> None:
        self.color_map = self._make_color_map(name)
        self.image_item.setColorMap(self.color_map)
        self.color_bar.setColorMap(self.color_map)

    def update_from_worker(self) -> None:
        latest_frame_packet = None
        try:
            while not self.frame_queue.empty():
                packet = self.frame_queue.get_nowait()
                if packet["type"] == "status":
                    self._apply_status(packet["status"])
                elif packet["type"] == "frame":
                    latest_frame_packet = packet
        except queue.Empty:
            pass

        if latest_frame_packet is None:
            return

        frame = latest_frame_packet.get("frame")
        if latest_frame_packet.get("shared") and self.shared_frame is not None:
            frame_shape = tuple(latest_frame_packet.get("shape", (0, 0)))
            if len(frame_shape) == 2 and frame_shape[0] > 0 and frame_shape[1] > 0:
                frame = self.shared_frame[: frame_shape[0], : frame_shape[1]].copy()
        if frame is not None:
            self._apply_frame(frame, latest_frame_packet["measurement"])

    def _hyperspectral_metadata(self) -> dict:
        """Camera state embedded into the saved hyperspectral hypercube metadata."""
        s = self.latest_status or {}
        return {
            "camera_serial": s.get("serial_number"),
            "exposure_ms": s.get("exposure_ms"),
            "averaging": s.get("average_count"),
            "binning": s.get("binning"),
            "roi_hpos_vpos_hsize_vsize": [s.get("roi_hpos"), s.get("roi_vpos"),
                                          s.get("roi_hsize"), s.get("roi_vsize")],
            "fpa_temp_k": s.get("fpa_temp_k"),
            "board_temp_c": s.get("board_temp_c"),
            "nuc_corrected": (self.nuc_checkbox.isChecked()
                              if hasattr(self, "nuc_checkbox") else None),
            "save_filename_camera": self.save_filename,
        }

    def _apply_status(self, status: dict) -> None:
        self.latest_status = status     # keep for hyperspectral metadata
        self.backend_label.setText(f"Backend: {status.get('backend', 'unknown')}")
        requested_mode = status.get("requested_mode", self.current_mode) or self.current_mode
        self.current_mode = requested_mode
        self.mode_label.setText(f"Requested mode: {requested_mode}")
        if self.mode_combo.currentText() != requested_mode:
            self.mode_combo.setCurrentText(requested_mode)

        width = status.get("width", 0)
        height = status.get("height", 0)
        resolution = f"{width} x {height}" if width and height else "-"
        self.resolution_label.setText(f"Resolution: {resolution}")
        self.serial_label.setText(f"Serial: {status.get('serial_number') or '-'}")

        average_count = int(status.get("average_count", 1) or 1)
        exposure_ms = float(status.get("exposure_ms", 0.3) or 0.3)
        self.average_label.setText(f"Averaging: {average_count}")
        self.exposure_status_label.setText(f"Exposure: {exposure_ms:.2f} ms")
        if self.average_spin.value() != average_count:
            self.average_spin.blockSignals(True)
            self.average_spin.setValue(average_count)
            self.average_spin.blockSignals(False)
        self._set_integration_value(exposure_ms, emit=False)

        # Binning (discrete) -- keep the combo in sync with the camera.
        binning = int(status.get("binning", 1) or 1)
        if hasattr(self, "binning_combo") and self.binning_combo.currentText() != str(binning):
            self.binning_combo.blockSignals(True)
            self.binning_combo.setCurrentText(str(binning))
            self.binning_combo.blockSignals(False)

        # (Camera ROI is driven from the live-view box + Apply, not from status.)

        # Sensor temperature (°C; the Orca reports it via DCAM, the Thorlabs
        # TSI SDK does not). NaN -> "--".
        board = float(status.get("board_temp_c", float("nan")))
        b_txt = f"{board:.1f} °C" if board == board else "-- °C"
        self.temp_value_label.setText(f"Sensor: {b_txt}")

        state = "connected" if status.get("connected") else "offline"
        acquisition = "acquiring" if status.get("acquiring") else "idle"
        self.status_label.setText(f"Camera is {state}, {acquisition}. {status.get('message', '')}")

    def _apply_frame(self, frame: np.ndarray, measurement: dict) -> None:
        self.latest_frame = frame

        # Background capture: average N incoming frames into background_frame.
        if self._bg_capture_remaining > 0:
            f32 = frame.astype(np.float32)
            self._bg_accum = f32 if self._bg_accum is None else self._bg_accum + f32
            self._bg_capture_remaining -= 1
            if self._bg_capture_remaining == 0:
                n = max(1, int(self.bg_average_frames))
                self.background_frame = self._bg_accum / n
                self._bg_accum = None
                self.bg_status_label.setText(f"Background: captured (avg {n})")
            else:
                self.bg_status_label.setText(
                    f"Background: capturing ({self._bg_capture_remaining})...")

        subtracting = self.use_bg_subtraction and self.background_frame is not None
        if subtracting:
            display_frame = frame.astype(np.float32) - self.background_frame
        else:
            display_frame = frame
        self.last_display_frame = display_frame

        self.image_item.setImage(display_frame, autoLevels=False)
        self.analysis_frame_counter += 1
        if self.analysis_frame_counter % 3 == 0:
            if subtracting:
                if self.auto_scale_display:
                    if self.zero_floor_display:
                        # Floor at 0: colorbar runs 0..max, so zero is the bottom.
                        fmax = float(np.nanmax(display_frame)) if display_frame.size else 1.0
                        self.color_bar.setLevels((0.0, max(fmax, 1.0)))
                    else:
                        # Symmetric ±range (diverging view, zero in the middle).
                        max_abs = float(np.nanmax(np.abs(display_frame))) if display_frame.size else 1.0
                        max_abs = max(max_abs, 1.0)
                        self.color_bar.setLevels((-max_abs, max_abs))
                else:
                    # Fixed range: honor the user's Min (their zero) and Max.
                    lo = float(self.display_min_spin.value())
                    hi = float(self.display_max_spin.value())
                    if hi <= lo:
                        hi = lo + 1.0
                    self.color_bar.setLevels((lo, hi))
            else:
                if self.auto_scale_display:
                    fmin = float(np.nanmin(display_frame)) if display_frame.size else 0.0
                    fmax = float(np.nanmax(display_frame)) if display_frame.size else 1.0
                    if fmax <= fmin:
                        fmax = fmin + 1.0
                    self.color_bar.setLevels((fmin, fmax))
                else:
                    lo = float(self.display_min_spin.value())
                    hi = float(self.display_max_spin.value())
                    if hi <= lo:
                        hi = lo + 1.0
                    self.color_bar.setLevels((lo, hi))
            try:
                self._display_levels = tuple(self.color_bar.levels())
            except Exception:  # noqa: BLE001
                pass
            self._update_crosshair()
            self._update_profiles(display_frame)

        self.frame_count += 1
        now = time.time()
        if now - self.last_fps_update >= 1.0:
            fps = self.frame_count / (now - self.last_fps_update)
            self.fps_label.setText(f"FPS: {fps:.1f}")
            self.frame_count = 0
            self.last_fps_update = now

    def closeEvent(self, event) -> None:
        if hasattr(self, "measure_panel"):
            self.measure_panel.shutdown()
        if hasattr(self, "stages_panel"):
            self.stages_panel.shutdown()
        self.control_queue.put({"type": "stop"})
        if self.shared_frame_handle is not None:
            self.shared_frame_handle.close()
        super().closeEvent(event)
