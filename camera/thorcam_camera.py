"""
thorcam_camera.py -- Thorlabs scientific camera (ThorCam, TSI SDK) backend.

Implements the app's CameraInterface on top of the Thorlabs Scientific Imaging
Python SDK (thorlabs_tsi_sdk), so the whole acquisition / DSP / viewer stack
works unchanged with a Thorlabs camera (Zelux, Kiralux, Quantalux, CS-series)
in place of the Hamamatsu Orca. The connection sequence is the one of the
Smaract_thorcam.py alignment script, step by step:

    sdk = TLCameraSDK()
    cams = sdk.discover_available_cameras()
    camera = sdk.open_camera(cams[0])
    camera.exposure_time_us = 11000                  # exposure, in microseconds
    camera.frames_per_trigger_zero_for_unlimited = 0 # continuous (video) mode
    camera.image_poll_timeout_ms = 1000              # poll timeout
    old_roi = camera.roi                             # remembered, restored at the end
    camera.arm(2)                                    # 2 frames buffered
    camera.issue_software_trigger()                  # starts the free-running stream
    frame = camera.get_pending_frame_or_null()       # one frame per poll
    image = np.copy(frame.image_buffer)              # the buffer is reused: copy it
    ...
    camera.disarm(); camera.roi = old_roi            # camera / sdk disposed

Interface contract (see camera/camera_interface.py):
    connect() -> CameraStatus
    disconnect() -> None
    start_acquisition() / stop_acquisition() -> None     (arm + trigger / disarm)
    get_frame() -> np.ndarray | None                     2-D uint16 (height, width)
    set_exposure(exposure_ms: float) -> None
    set_average(int) -> None                             host-side averaging
    get_status() -> CameraStatus
    self.status : CameraStatus                           live attribute the worker reads

Optional hooks the camera worker calls via hasattr():
    set_binning / get_binning / set_roi / set_full_frame / get_roi
        (the worker stops the acquisition around these: the TSI SDK only
         accepts ROI and binning changes while the camera is disarmed)
    reconnect()             -> re-open the camera after a drop

Pixel values are delivered as uint16 whatever the sensor bit depth (10, 12,
14 or 16 bit: see status.message after connect); the pipeline expects uint16.
The TSI SDK reports no sensor temperature, so refresh_temperatures() is not
provided and the viewer shows "-- °C".

Requirements: the `thorlabs_tsi_sdk` package from the Thorlabs Scientific
Camera SDK (pip install of the zip shipped with ThorCam); its native DLLs
(thorlabs_tsi_camera_sdk.dll ...) must be reachable on PATH, which the pip
package arranges by itself. If the SDK is missing, connect() returns a status
with connected=False and the reason; use --mode mock for offline work.
"""
from __future__ import annotations

import time
import numpy as np

from .camera_interface import CameraInterface, CameraStatus, copy_camera_status

# Host-side averaging cap (frames combined per get_frame when average > 1).
_MAX_AVERAGE = 256
# Values of the Smaract_thorcam.py script.
_DEFAULT_EXPOSURE_MS = 11.0
_FRAMES_TO_BUFFER = 2            # camera.arm(2)
_POLL_TIMEOUT_MS = 1000          # camera.image_poll_timeout_ms

# The TSI SDK allows ONE TLCameraSDK instance per process: it is created on the
# first connect and kept for the life of the process (disposed at disconnect
# only when no camera is open any more), so that connect / disconnect /
# reconnect cycles do not hit "TLCameraSDK is already in use".
_SDK = None


def _get_sdk():
    """The process-wide TLCameraSDK, created on first use."""
    global _SDK
    if _SDK is None:
        from thorlabs_tsi_sdk.tl_camera import TLCameraSDK
        _SDK = TLCameraSDK()
    return _SDK


def _dispose_sdk() -> None:
    global _SDK
    if _SDK is not None:
        try:
            _SDK.dispose()
        except Exception:  # noqa: BLE001
            pass
        _SDK = None


class ThorCamera(CameraInterface):
    """Thorlabs scientific camera exposed through the app's CameraInterface."""

    def __init__(self,
                 camera_index: int = 0,
                 exposure_ms: float = _DEFAULT_EXPOSURE_MS,
                 binning: int = 1) -> None:
        self._cam = None                 # TLCamera (lazy: needs the SDK + a camera)
        self._camera_index = int(camera_index)
        self._binning = int(binning)
        self._old_roi = None             # ROI at connect, restored at disconnect
        self.exposure_ms = float(exposure_ms)
        self.average_count = 1
        self.connected = False
        self.acquiring = False
        self.frame_index = 0

        self.status = CameraStatus(
            connected=False,
            acquiring=False,
            backend="thorcam",
            message="Thorlabs camera idle",
            width=0,
            height=0,
            serial_number="",
            requested_mode="thorcam",
            startup_profile="thorcam",
            selected_device_index=self._camera_index,
            average_count=1,
            exposure_ms=self.exposure_ms,
            binning=self._binning,
        )

    # -- connection ----------------------------------------------------------
    def connect(self) -> CameraStatus:
        # 1. the SDK (loads thorlabs_tsi_camera_sdk.dll)
        try:
            sdk = _get_sdk()
        except Exception as exc:  # noqa: BLE001
            self._fail(f"Thorlabs TSI SDK not available: {exc}")
            return self.get_status()
        # 2. discover and open the camera, as in Smaract_thorcam.py
        try:
            available = list(sdk.discover_available_cameras())
        except Exception as exc:  # noqa: BLE001
            self._fail(f"discover_available_cameras() raised: {exc}")
            return self.get_status()
        if len(available) <= self._camera_index:
            self._fail("no Thorlabs camera detected" if not available else
                       f"only {len(available)} Thorlabs camera(s) found, "
                       f"index {self._camera_index} requested")
            return self.get_status()
        try:
            self._cam = sdk.open_camera(available[self._camera_index])
        except Exception as exc:  # noqa: BLE001
            self._fail(f"open_camera({available[self._camera_index]!r}) raised: {exc}")
            return self.get_status()
        # 3. the same initial settings as the script: exposure, continuous
        #    (free-running) mode, poll timeout; the ROI is remembered so that
        #    disconnect() hands the camera back as it was found.
        try:
            self._old_roi = self._cam.roi
            self._cam.frames_per_trigger_zero_for_unlimited = 0
            self._cam.image_poll_timeout_ms = _POLL_TIMEOUT_MS
            self._refresh_geometry()               # exposure limits first ...
            self.set_exposure(self.exposure_ms)    # ... then the clamped exposure
            if self._binning != 1:
                self.set_binning(self._binning)
        except Exception as exc:  # noqa: BLE001
            self._fail(f"Thorlabs camera setup raised: {exc}")
            return self.get_status()

        self.connected = True
        self.status.connected = True
        model = self._safe(lambda: str(self._cam.model), "Thorlabs camera")
        serial = self._safe(lambda: str(self._cam.serial_number), str(available[self._camera_index]))
        self.status.serial_number = f"{model} {serial}".strip()
        bits = self._safe(lambda: int(self._cam.bit_depth), 0)
        self.status.message = (f"Thorlabs camera connected -- {self.status.serial_number}"
                               + (f", {bits}-bit" if bits else ""))
        return self.get_status()

    def disconnect(self) -> None:
        self.stop_acquisition()
        if self._cam is not None:
            try:
                if self._old_roi is not None:
                    self._cam.roi = self._old_roi      # as in the script
            except Exception:  # noqa: BLE001
                pass
            try:
                self._cam.dispose()
            except Exception:  # noqa: BLE001
                pass
        self._cam = None
        self._old_roi = None
        self.connected = False
        self.status.connected = False
        self.status.message = "Thorlabs camera disconnected"
        _dispose_sdk()

    def reconnect(self) -> bool:
        """Re-open the camera after a drop (called by the worker's auto-heal)."""
        try:
            self.disconnect()
        except Exception:  # noqa: BLE001
            pass
        self.connect()
        if self.connected:
            self.start_acquisition()
        return self.connected

    # -- acquisition ---------------------------------------------------------
    def start_acquisition(self) -> None:
        """arm(2) + software trigger: with frames_per_trigger = 0 the camera
        then streams continuously until disarm()."""
        if not (self.connected and self._cam is not None):
            return
        try:
            if not self._cam.is_armed:
                self._cam.arm(_FRAMES_TO_BUFFER)
            self._cam.issue_software_trigger()
            self.acquiring = True
            self.status.acquiring = True
            self.status.message = "Thorlabs camera acquisition running"
        except Exception as exc:  # noqa: BLE001
            self.status.message = f"Thorlabs start_acquisition failed: {exc}"

    def stop_acquisition(self) -> None:
        self.acquiring = False
        self.status.acquiring = False
        if self._cam is not None:
            try:
                if self._cam.is_armed:
                    self._cam.disarm()
            except Exception:  # noqa: BLE001
                pass
        self.status.message = "Thorlabs camera acquisition stopped"

    def get_frame(self) -> np.ndarray | None:
        if not (self.connected and self.acquiring and self._cam is not None):
            return None
        frame = self._poll()
        if frame is None:
            return None

        if self.average_count > 1:
            frame = self._averaged(frame)

        self.frame_index += 1
        self.status.frame_counter = self.frame_index
        self.status.raw_peak_count = float(frame.max()) if frame.size else 0.0
        # The pipeline expects uint16 (the SDK delivers ushort already; the
        # averaged frame is float).
        if frame.dtype != np.uint16:
            frame = np.clip(frame, 0, 65535).astype(np.uint16)
        return frame

    def _poll(self) -> np.ndarray | None:
        """One frame from the stream (blocks at most image_poll_timeout_ms).
        The SDK reuses image_buffer at the next poll, hence the copy."""
        try:
            f = self._cam.get_pending_frame_or_null()
        except Exception:  # noqa: BLE001
            return None
        if f is None:
            return None
        return np.copy(f.image_buffer)

    def _averaged(self, first: np.ndarray) -> np.ndarray:
        """Host-side averaging: combine N successive frames of the stream."""
        acc = first.astype(np.float64)
        got = 1
        deadline = time.time() + 2.0
        while got < self.average_count and time.time() < deadline:
            f = self._poll()
            if f is None:
                continue
            acc += f
            got += 1
        return acc / got

    # -- settings ------------------------------------------------------------
    def set_exposure(self, exposure_ms: float) -> None:
        # Clamp to the limits the camera reports (exposure_time_range_us), so
        # the cached value stays honest; the SDK wants microseconds.
        self.exposure_ms = float(np.clip(float(exposure_ms),
                                         self.status.exposure_min_ms,
                                         self.status.exposure_max_ms))
        self.status.exposure_ms = self.exposure_ms
        if self._cam is not None:
            try:
                self._cam.exposure_time_us = int(round(self.exposure_ms * 1000.0))
                self.exposure_ms = float(self._cam.exposure_time_us) / 1000.0
                self.status.exposure_ms = self.exposure_ms
            except Exception as exc:  # noqa: BLE001
                self.status.message = f"set_exposure failed: {exc}"

    def set_average(self, average_count: int) -> None:
        self.average_count = int(np.clip(average_count, 1, _MAX_AVERAGE))
        self.status.average_count = self.average_count
        self.status.message = f"Thorlabs averaging set to {self.average_count}"

    # -- hardware binning / ROI ---------------------------------------------
    # The SDK accepts these only while disarmed; the worker stops acquisition
    # around the change and restarts it, so these just forward to the camera.
    def set_binning(self, binning: int) -> None:
        self._binning = int(binning)
        if self._cam is not None:
            try:
                b = int(np.clip(self._binning, self._cam.binx_range.min, self._cam.binx_range.max))
                self._cam.binx = b
                self._cam.biny = b
            except Exception as exc:  # noqa: BLE001
                self.status.message = f"set_binning failed: {exc}"
        self._refresh_geometry()
        self.status.message = f"Thorlabs binning set to {self.status.binning}"

    def get_binning(self) -> int:
        return self.status.binning

    def set_roi(self, hsize: int, vsize: int, hpos: int = 0, vpos: int = 0) -> None:
        """Hardware ROI in UNBINNED sensor pixels (the app's convention). The
        SDK takes the corners (upper-left, lower-right, inclusive)."""
        if self._cam is not None:
            try:
                from thorlabs_tsi_sdk.tl_camera import ROI
                w = int(self._cam.sensor_width_pixels)
                h = int(self._cam.sensor_height_pixels)
                hsize = int(hsize) or w
                vsize = int(vsize) or h
                hpos = int(np.clip(int(hpos), 0, w - 1))
                vpos = int(np.clip(int(vpos), 0, h - 1))
                x1 = int(np.clip(hpos + hsize - 1, hpos, w - 1))
                y1 = int(np.clip(vpos + vsize - 1, vpos, h - 1))
                self._cam.roi = ROI(hpos, vpos, x1, y1)
            except Exception as exc:  # noqa: BLE001
                self.status.message = f"set_roi failed: {exc}"
        self._refresh_geometry()
        self.status.message = (f"Thorlabs ROI {self.status.roi_hsize}x{self.status.roi_vsize} "
                               f"@ ({self.status.roi_hpos},{self.status.roi_vpos})")

    def set_full_frame(self) -> None:
        if self._cam is not None:
            try:
                from thorlabs_tsi_sdk.tl_camera import ROI
                self._cam.roi = ROI(0, 0, int(self._cam.sensor_width_pixels) - 1,
                                    int(self._cam.sensor_height_pixels) - 1)
            except Exception as exc:  # noqa: BLE001
                self.status.message = f"set_full_frame failed: {exc}"
        self._refresh_geometry()
        self.status.message = "Thorlabs ROI reset to full frame"

    def get_roi(self) -> dict:
        return {"hsize": self.status.roi_hsize, "vsize": self.status.roi_vsize,
                "hpos": self.status.roi_hpos, "vpos": self.status.roi_vpos}

    def get_status(self) -> CameraStatus:
        return copy_camera_status(self.status)

    # -- helpers -------------------------------------------------------------
    def _refresh_geometry(self) -> None:
        cam = self._cam
        if cam is None:
            return
        try:
            self.status.binning = int(cam.binx)
        except Exception:  # noqa: BLE001
            self.status.binning = self._binning
        try:
            r = cam.roi                                   # unbinned sensor px, inclusive corners
            self.status.roi_hpos = int(r.upper_left_x_pixels)
            self.status.roi_vpos = int(r.upper_left_y_pixels)
            self.status.roi_hsize = int(r.lower_right_x_pixels) - int(r.upper_left_x_pixels) + 1
            self.status.roi_vsize = int(r.lower_right_y_pixels) - int(r.upper_left_y_pixels) + 1
        except Exception:  # noqa: BLE001
            pass
        try:
            self.status.sensor_width = int(cam.sensor_width_pixels)
            self.status.sensor_height = int(cam.sensor_height_pixels)
        except Exception:  # noqa: BLE001
            pass
        # Exposure limits (microseconds in the SDK) can depend on the readout.
        try:
            rng = cam.exposure_time_range_us
            self.status.exposure_min_ms = float(rng.min) / 1000.0
            self.status.exposure_max_ms = float(rng.max) / 1000.0
        except Exception:  # noqa: BLE001
            pass
        try:
            self.status.width = int(cam.image_width_pixels)   # delivered (binned) frame size
            self.status.height = int(cam.image_height_pixels)
        except Exception:  # noqa: BLE001
            pass

    def _fail(self, message: str) -> None:
        if self._cam is not None:
            try:
                self._cam.dispose()
            except Exception:  # noqa: BLE001
                pass
        self._cam = None
        self.connected = False
        self.status.connected = False
        self.status.acquiring = False
        self.status.message = message

    @staticmethod
    def _safe(fn, default):
        try:
            return fn()
        except Exception:  # noqa: BLE001
            return default


if __name__ == "__main__":
    cam = ThorCamera()
    st = cam.connect()
    print("connected:", st.connected, "|", st.message)
    if st.connected:
        cam.start_acquisition()
        time.sleep(0.2)
        f = cam.get_frame()
        print("frame:", None if f is None else (f.shape, f.dtype, int(f.max())))
        cam.stop_acquisition()
        cam.disconnect()
