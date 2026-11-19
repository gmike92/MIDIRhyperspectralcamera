from __future__ import annotations

from .camera_interface import CameraInterface
from .mock_camera import MockCamera


def create_camera(mode: str = "auto") -> CameraInterface:
    """Create a camera backend.

    mode: "thorcam" (Thorlabs scientific camera via the TSI SDK), "orca"
    (Hamamatsu Orca Flash via DCAM), "irc806" (IRCameras IRC806 via Pleora
    eBUS), "mock" (synthetic beam), or "auto" (try the Thorlabs camera, fall
    back to mock if the SDK can't load).
    """
    normalized = (mode or "auto").lower()

    if normalized == "mock":
        return MockCamera()

    if normalized in ("irc806", "irc", "ircameras"):
        try:
            from .irc806_camera import Irc806Camera
            return Irc806Camera()
        except Exception:  # noqa: BLE001  (eBUS/pythonnet not available -> mock)
            return MockCamera()

    if normalized in ("orca", "hamamatsu", "dcam"):
        try:
            from .orca_camera import OrcaCamera
            return OrcaCamera()
        except Exception:  # noqa: BLE001  (DCAM not available -> mock)
            return MockCamera()

    if normalized in ("thorcam", "thorlabs", "tsi", "auto"):
        try:
            from .thorcam_camera import ThorCamera
            return ThorCamera()
        except Exception:  # noqa: BLE001  (thorlabs_tsi_sdk not installed -> mock)
            return MockCamera()

    return MockCamera()
