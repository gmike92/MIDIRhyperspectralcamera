"""
kinesis_stage.py -- Thorlabs KDC101-driven linear stage, millimetre interface.

`KinesisStage` taken verbatim from the `extended-resolution` branch's
`instruments/stage_driver.py`, where it drives three identical MTS50-Z8 motors.
It drives the three plate motors here (see `ui/plate_stages_panel.py`).

Several identical KDC101s on one PC are told apart ONLY by serial number, so
each driver instance is pinned to its own serial; when a serial is not given,
`exclude` keeps an auto-pick from grabbing a controller another motor owns.

Backends tried, in order (first that works wins):
    1. pylablib    -> Thorlabs.KinesisMotor
    2. thorlabs_apt
    3. pythonnet   -> Thorlabs.MotionControl Kinesis .NET DLLs
    4. simulate    (no hardware)

Usage:
    from instruments.kinesis_stage import KinesisStage
    st = KinesisStage(serial="27256774", stage_name="MTS50-Z8", name="Plate 1")
    st.connect(simulate=True)        # or connect() for real hardware
    st.home()
    st.move_to_mm(12.5)
    print(st.get_position_mm(), "mm")
    st.disconnect()

Install (when hardware is here): `pip install pylablib` and/or Thorlabs
Kinesis (https://www.thorlabs.com/kinesis). thorlabs_apt is optional.
"""
from __future__ import annotations

import threading
import time
from typing import Optional


# Kinesis stage name -> (encoder counts per mm, travel in mm).
# Counts from the Thorlabs APT/Kinesis motor programming guide (Z8xx family:
# 512 counts/rev encoder x 67.49:1 gearbox on a 1 mm lead screw).
STAGE_TABLE = {
    "MTS50-Z8": (34304, 50.0),
    "MTS25-Z8": (34304, 25.0),
    "Z825B": (34304, 25.0),
    "Z812B": (34304, 12.0),
    "Z806": (34304, 6.0),
    "Z625B": (24600, 25.0),
    "Z612B": (24600, 12.0),
    "Z606": (24600, 6.0),
}
DEFAULT_STAGE = "MTS50-Z8"

# Full-travel homing of a 50 mm stage at the Kinesis default homing velocity
# takes ~1 min; give it headroom.
DEFAULT_HOME_TIMEOUT_S = 120.0


class KinesisStage:
    """Thorlabs KDC101-driven linear stage with a millimetre interface."""

    def __init__(self, serial: Optional[str] = None,
                 stage_name: str = DEFAULT_STAGE,
                 counts_per_mm: Optional[int] = None,
                 travel_mm: Optional[float] = None,
                 name: str = "") -> None:
        # Preferred serial: with several KDC101s on the same PC each driver
        # MUST target its own controller rather than auto-pick the first found.
        self.preferred_serial = str(serial) if serial else None
        self.stage_name = stage_name
        table_counts, table_travel = STAGE_TABLE.get(stage_name, (None, None))
        self.counts_per_mm = int(counts_per_mm or table_counts or 34304)
        self.travel_mm = float(travel_mm or table_travel or 50.0)
        self.name = name or stage_name
        self._tag = f"[{self.name}]"

        self.is_connected = False
        self.is_homed = False
        self.backend = None             # 'kinesis' | 'apt' | 'dotnet' | 'sim'
        self.serial = None
        # Why a failed connect() must remember: each backend attempt is tried in
        # turn and its exception swallowed so the next one gets a go, which used
        # to leave the caller with a bare False and the real reason (wrong
        # serial, device unplugged, Kinesis not installed) only on the console.
        self.last_error = ""
        self._stage = None              # underlying device object
        self._sim_pos_mm = 0.0
        self._exclude = set()           # serials to skip on auto-pick

        # One serial port, two threads: the GUI polls the position every 500 ms
        # while a worker thread is inside a blocking home/move. Interleaved
        # request/reply pairs desynchronise the APT stream, which surfaces as
        # "unexpected command received: expected 0x0412, got 0x042a". Blocking
        # operations take this lock; position/status reads only TRY to take it
        # and fall back to the last known value, so the GUI never freezes
        # behind a 60 s homing run.
        self._io = threading.RLock()
        self._last_pos_mm = 0.0
        self._last_moving = False

    # -- connection ----------------------------------------------------------
    def connect(self, serial: Optional[str] = None, simulate: bool = False,
                exclude=None) -> bool:
        if self.is_connected:
            return True
        serial = str(serial) if serial else self.preferred_serial
        # Serials of the OTHER Thorlabs controllers on this rig: when we have to
        # auto-pick (no serial) never grab one of theirs.
        self._exclude = set(str(s) for s in (exclude or []) if s)
        self._exclude.discard(serial)
        self.last_error = ""
        if simulate:
            self.backend = "sim"
            self.serial = serial or f"SIM-{self.name}"
            self.is_connected = True
            print(f"{self._tag} connected (SIMULATED)")
            return True
        attempts = {"pylablib": self._connect_kinesis,
                    "thorlabs_apt": self._connect_apt,
                    "Kinesis .NET": self._connect_dotnet}
        errors: dict = {}
        for label, attempt in attempts.items():
            try:
                if attempt(serial):
                    self.is_connected = True
                    print(f"{self._tag} connected via {self.backend} (serial {self.serial})")
                    return True
                errors[label] = "no matching device"
            except ImportError as e:
                errors[label] = f"not installed ({e})"
                print(f"{self._tag} {label}: not installed ({e})")
            except Exception as e:  # noqa: BLE001
                errors[label] = str(e)
                print(f"{self._tag} {label} failed: {e}")
        self.last_error = self._explain(errors)
        print(f"{self._tag} {self.last_error}")
        return False

    def _explain(self, errors: dict) -> str:
        """One readable reason for a failed connect, for the GUI status line.

        A missing pylablib/thorlabs_apt on its own is normal (this rig drives
        Kinesis through pythonnet), so an import error is only worth reporting
        when EVERY backend is missing. Otherwise the message from the backend
        that actually reached the hardware is the one that matters -- typically
        `_pick_serial` saying the requested serial is not among those present.
        """
        real = {k: v for k, v in errors.items() if "not installed" not in v}
        if not real:
            return ("no Thorlabs backend available -- install Thorlabs Kinesis "
                    "and `pip install pythonnet`, or `pip install pylablib`. "
                    + "; ".join(f"{k}: {v}" for k, v in errors.items()))
        if all(v == "no matching device" for v in real.values()):
            if self.preferred_serial:
                return f"no Thorlabs controller found for serial {self.preferred_serial}"
            return ("no free Thorlabs controller left -- every device present is "
                    "already claimed by another motor")
        return "; ".join(f"{k}: {v}" for k, v in real.items()
                         if v != "no matching device")

    def _pick_serial(self, serial: Optional[str], present: list) -> Optional[str]:
        """Resolve the serial to open from the devices actually present."""
        present = [str(s) for s in present]
        if serial:
            if serial not in present:
                raise RuntimeError(
                    f"serial {serial} not found (Thorlabs devices present: {present}). "
                    "Check the USB connection and that the KDC101 is powered.")
            return serial
        free = [s for s in present if s not in self._exclude]
        return free[0] if free else None

    def _connect_kinesis(self, serial: Optional[str]) -> bool:
        from pylablib.devices import Thorlabs
        devices = Thorlabs.list_kinesis_devices()
        sn = self._pick_serial(serial, [d[0] for d in devices])
        if sn is None:
            return False
        # scale=counts_per_mm -> pylablib works in user units of 1 mm, so
        # move_to/get_position are in mm (velocity in mm/s).
        self._stage = Thorlabs.KinesisMotor(sn, scale=self.counts_per_mm)
        # A KDC101's status reply is 0x042A (pylablib picks status command
        # 0x0429 for every non-MPC model). pylablib registers the OTHER status
        # mode's reply, 0x0491, as a background message but not this one, so a
        # status update that arrives unprompted -- which the controller does
        # once anything has enabled automatic updates -- makes the next query
        # raise instead of skipping it. Registering it lets recv_comm count and
        # discard the stray message and resynchronise on the real reply.
        try:
            self._stage.add_background_comm(0x042A)     # status update
        except Exception as e:  # noqa: BLE001
            print(f"{self._tag} could not register 0x042A as background: {e}")
        self.backend, self.serial = "kinesis", str(sn)
        return True

    def _connect_apt(self, serial: Optional[str]) -> bool:
        import thorlabs_apt as apt
        devices = apt.list_available_devices()
        sn = self._pick_serial(serial, [d[1] for d in devices])
        if sn is None:
            return False
        self._stage = apt.Motor(int(sn))
        self.backend, self.serial = "apt", str(sn)
        return True

    def _connect_dotnet(self, serial: Optional[str]) -> bool:
        import os
        import sys
        import clr  # pythonnet
        kinesis = r"C:\Program Files\Thorlabs\Kinesis"
        if kinesis not in sys.path:
            sys.path.append(kinesis)
        try:
            os.add_dll_directory(kinesis)   # let dependent native DLLs resolve
        except Exception:  # noqa: BLE001
            pass
        clr.AddReference("Thorlabs.MotionControl.DeviceManagerCLI")
        clr.AddReference("Thorlabs.MotionControl.GenericMotorCLI")
        clr.AddReference("Thorlabs.MotionControl.KCube.DCServoCLI")
        from Thorlabs.MotionControl.DeviceManagerCLI import DeviceManagerCLI
        from Thorlabs.MotionControl.KCube.DCServoCLI import KCubeDCServo
        DeviceManagerCLI.BuildDeviceList()
        sn = self._pick_serial(serial, list(DeviceManagerCLI.GetDeviceList()))
        if sn is None:
            return False
        try:
            dev = KCubeDCServo.CreateKCubeDCServo(sn)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"KDC101 {sn}: cannot load device configuration ({e}). Open the "
                "Thorlabs Kinesis app, select this controller, assign the actuator "
                f"({self.stage_name}) under Settings -> Device, then retry.") from e
        dev.Connect(sn)
        dev.WaitForSettingsInitialized(5000)
        dev.StartPolling(250)
        time.sleep(0.25)
        dev.EnableDevice()
        time.sleep(0.25)
        # Load the actuator calibration and pin it to our stage so MoveTo /
        # Position use real mm instead of raw device units.
        config = dev.LoadMotorConfiguration(sn)
        if self.stage_name:
            try:
                config.DeviceSettingsName = self.stage_name
                config.UpdateCurrentConfiguration()
                try:
                    dev.SetSettings(dev.MotorDeviceSettings, True, False)
                except Exception:  # noqa: BLE001
                    pass
                print(f"{self._tag} applied stage settings '{self.stage_name}'")
            except Exception as e:  # noqa: BLE001
                print(f"{self._tag} WARNING: could not apply stage settings "
                      f"'{self.stage_name}' ({e}); positions may be in device units")
        self._stage = dev
        self.backend, self.serial = "dotnet", str(sn)
        return True

    def disconnect(self) -> None:
        if not self.is_connected:
            return
        try:
            with self._io:
                if self.backend == "kinesis" and self._stage is not None:
                    self._stage.close()
                elif self.backend == "dotnet" and self._stage is not None:
                    self._stage.StopPolling()
                    self._stage.Disconnect()
        except Exception as e:  # noqa: BLE001
            print(f"{self._tag} disconnect warning: {e}")
        self._stage = None
        self.is_connected = False
        self.is_homed = False
        print(f"{self._tag} disconnected")

    # -- homing / motion -----------------------------------------------------
    def home(self, timeout_s: float = DEFAULT_HOME_TIMEOUT_S) -> bool:
        if not self.is_connected:
            return False
        with self._io:          # no position polling while the stream is busy
            if self.backend == "sim":
                self._sim_pos_mm = 0.0
            elif self.backend == "kinesis":
                self._stage.home(sync=True, timeout=timeout_s)
            elif self.backend == "apt":
                self._stage.move_home(blocking=True)
            elif self.backend == "dotnet":
                self._stage.Home(int(timeout_s * 1000))
        self.is_homed = True
        print(f"{self._tag} homed")
        return True

    def in_travel(self, position_mm: float) -> bool:
        return 0.0 <= float(position_mm) <= self.travel_mm

    def move_to_mm(self, position_mm: float, wait: bool = True) -> bool:
        if not self._can_move():
            return False
        if not self.in_travel(position_mm):
            print(f"{self._tag} target {position_mm:.4f} mm outside travel "
                  f"0 .. {self.travel_mm:g} mm -- move refused")
            return False
        with self._io:
            if self.backend == "sim":
                self._sim_pos_mm = float(position_mm)
            elif self.backend == "kinesis":
                self._stage.move_to(float(position_mm))
                if wait:
                    self._stage.wait_move()
            elif self.backend == "apt":
                self._stage.move_to(float(position_mm), blocking=wait)
            elif self.backend == "dotnet":
                from System import Decimal
                self._stage.MoveTo(Decimal(float(position_mm)), 60000 if wait else 0)
        return True

    def move_relative_mm(self, delta_mm: float, wait: bool = True) -> bool:
        # The lock is re-entrant, so holding it across the read keeps another
        # thread from moving the stage between the read and the move.
        with self._io:
            return self.move_to_mm(self.get_position_mm() + delta_mm, wait)

    def get_position_mm(self) -> float:
        """Current position in mm; the last known value while the stage is busy.

        Never blocks: this is called from the GUI thread on a 500 ms timer, and
        waiting here for a homing run to finish would freeze the window. When a
        blocking operation holds the port we return the cached reading instead
        of talking over it.
        """
        if not self.is_connected:
            return self._sim_pos_mm
        if self.backend == "sim":
            return self._sim_pos_mm
        if not self._io.acquire(blocking=False):
            return self._last_pos_mm
        try:
            if self.backend == "kinesis":
                self._last_pos_mm = float(self._stage.get_position())
            elif self.backend == "apt":
                self._last_pos_mm = float(self._stage.position)
            elif self.backend == "dotnet":
                from System import Decimal
                self._last_pos_mm = float(Decimal.ToDouble(self._stage.Position))
        except Exception as e:  # noqa: BLE001
            print(f"{self._tag} position read warning: {e}")
        finally:
            self._io.release()
        return self._last_pos_mm

    def is_moving(self) -> bool:
        if not self.is_connected or self.backend == "sim":
            return False
        if not self._io.acquire(blocking=False):
            return True     # the port is held by a blocking move/home
        try:
            if hasattr(self._stage, "is_moving"):
                self._last_moving = bool(self._stage.is_moving())
            elif hasattr(self._stage, "IsDeviceBusy"):
                self._last_moving = bool(self._stage.IsDeviceBusy)
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._io.release()
        return self._last_moving

    def stop(self) -> None:
        """Abort motion. Deliberately does NOT take `_io`: the thread running a
        blocking move holds it until the move ends, which is exactly when a
        stop has to get through. The stop confirmation (APT 0x0466) is a
        background message, so cutting in does not desynchronise the stream.
        """
        if not self.is_connected:
            return
        try:
            if self.backend == "kinesis":
                self._stage.stop()
            elif self.backend == "apt":
                self._stage.stop_profiled()
            elif self.backend == "dotnet":
                self._stage.StopImmediate()
        except Exception as e:  # noqa: BLE001
            print(f"{self._tag} stop warning: {e}")

    def _can_move(self) -> bool:
        if not self.is_connected:
            print(f"{self._tag} not connected")
            return False
        if not self.is_homed:
            print(f"{self._tag} not homed -- call home() first")
            return False
        return True

