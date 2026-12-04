"""
hydraharp_hh400.py -- PicoQuant HydraHarp 400 as the acquisition app's signal
source, in the place the SR865A lock-in occupies on the `LIA_mcs2` branch.

The experiment here is NOT time-correlated: an APD looks at one beam and the
quantity of interest is simply "how much light is there right now", read once
per stage position. So the device is driven as a photon COUNTER, and the two
things it can report are

    "Count rate"  -- counts per second on one input channel, read from the
                     hardware rate meter (HH_GetCountRate). The meter is free
                     running and refreshes every 100 ms, so `gate_s` is honoured
                     by averaging ceil(gate_s / 0.1) successive meter values.
                     Needs no sync signal and cannot overrun; this is the
                     default and the one to use unless you need the other.
    "Counts"      -- photons on that channel inside a gate of exactly `gate_s`,
                     by running a T2 measurement and counting the event records
                     (HH_StartMeas / HH_ReadFiFo). Slower and it must keep up
                     with the FIFO, but the integration window is exact and the
                     result is a count, so its error bar is sqrt(N).
    "Sync rate"   -- the rate meter on the sync input, for diagnostics.

Why T2 and not histogram mode: histogramming is TCSPC, it needs a sync pulse
and builds a decay curve. With a free-running APD and no sync there would be
nothing to histogram. T2 mode time-tags every event on its own, which is why it
can be used as an exact gated counter with the sync input left unconnected.

The device is driven through HHLIB v3 (hhlib64.dll, which comes with PicoQuant's
HydraHarp software or UniHarp -- see `dll_candidates` for where it is looked for
and the HHLIB_PATH override). The ctypes signatures follow PicoQuant's own demos:
https://github.com/PicoQuant/HH400-v3.x-Demos -- Windows/64bit/Python.

Interface compatibility: the scan engine (`instruments/lockin_scan.py`) and the
panels talk to whatever detector object they are given through a small common
surface -- `is_connected`, `read_channel(name)`, `time_constant`,
`filter_slope`, `settings_snapshot()`, `backend`, `set_sim_position()`. This
class provides exactly that, with `time_constant` being the gate time, so the
scan's "is the dwell long enough?" check reads as "how many gates go into one
point". Nothing else had to learn what a photon counter is.

    from instruments.hydraharp_hh400 import HydraHarpHH400
    hh = HydraHarpHH400()
    hh.connect("hh400", "0")          # or ("sim", "") for no hardware
    hh.input_channel = 0
    hh.gate_s = 0.1
    print(hh.read_channel("Count rate"), "cps")
    hh.disconnect()
"""
from __future__ import annotations

import ctypes as ct
import glob
import math
import os
import random
import threading
import time
from ctypes import byref

# --- hhdefin.h ---------------------------------------------------------------
LIB_VERSION = "3.0"
MAXDEVNUM = 8
HHMAXINPCHAN = 8
TTREADMAX = 131072          # records per HH_ReadFiFo call
MODE_HIST = 0
MODE_T2 = 2
MODE_T3 = 3
FLAG_OVERFLOW = 0x0001
FLAG_FIFOFULL = 0x0002
ACQTMIN_MS = 1
ACQTMAX_MS = 360000000

#: The hardware rate meters are gated at 100 ms. Reading one faster than that
#: returns the SAME value again, which would look like a suspiciously quiet
#: detector, so every rate read waits out the remainder of the gate.
RATE_METER_GATE_S = 0.100

#: After HH_Initialize or HH_SetSyncDiv the rate meters need this long before
#: they read true (PicoQuant's demos use the same number).
RATE_SETTLE_S = 0.4

#: CFD discriminator limits, in mV (hhdefin.h: DISCRMIN/MAX, ZCMIN/MAX).
CFD_LEVEL_MIN_MV, CFD_LEVEL_MAX_MV = 0, 1000
CFD_ZC_MIN_MV, CFD_ZC_MAX_MV = 0, 40
CHANNEL_OFFSET_MIN_PS, CHANNEL_OFFSET_MAX_PS = -99999, 99999

#: Gate times offered in the GUI, in seconds. The hardware takes integer
#: milliseconds; 10 ms is already 10 rate-meter gates short of fresh, so the
#: shortest entries are only useful for "Counts".
GATE_TIMES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

#: name -> unit. The scan records one of these per stage position.
_CHANNELS = {
    "Count rate": "cps",
    "Counts": "counts",
    "Sync rate": "cps",
}

#: Typical APD dark + stray level for the simulator, counts per second.
SIM_BASE_RATE = 2.0e5


def channel_names() -> list:
    return list(_CHANNELS)


def channel_unit(name: str) -> str:
    return _CHANNELS.get(name, "")


#: 32-bit Python would need the 32-bit DLL; it is looked for so the error can
#: say which one was missing instead of "not found".
DLL_NAME = "hhlib64.dll" if ct.sizeof(ct.c_void_p) == 8 else "hhlib.dll"

#: Where the DLL is looked for after $HHLIB_PATH and PATH. Each PicoQuant
#: package that carries HHLib puts it in a folder of its own -- the HydraHarp
#: software, the HHLib v3 SDK, and UniHarp, which is the current unified
#: installer (C:\Program Files\PicoQuant\UniHarp) -- and none of them
#: necessarily copies it to System32, so the install root is globbed instead of
#: being named folder by folder.
DLL_GLOBS = [
    r"C:\Windows\System32\{}",
    r"C:\Program Files\PicoQuant\*\{}",
    r"C:\Program Files\PicoQuant\*\*\{}",
    r"C:\Program Files (x86)\PicoQuant\*\{}",
    r"C:\Program Files (x86)\PicoQuant\*\*\{}",
]

#: add_dll_directory handles, kept for the life of the process: the DLL can
#: load a dependency of its own lazily, long after WinDLL() returned, and that
#: only works while its folder is still on the search path.
_dll_dirs = {}


def _add_dll_dir(folder: str) -> None:
    """Let the loader find the DLL's neighbours.

    A DLL found by globbing sits in a folder that is not on PATH, and since
    Python 3.8 the folder of the DLL being loaded is no longer searched for its
    dependencies -- without this, a complete installation still fails to load
    with a bare "could not be found" naming nothing in particular.
    """
    key = os.path.normcase(folder)
    if key in _dll_dirs or not os.path.isdir(folder):
        return
    try:
        _dll_dirs[key] = os.add_dll_directory(folder)
    except (OSError, AttributeError):  # pre-3.8, or vanished between calls
        pass


def dll_candidates() -> list:
    """Every path worth trying, in order, without duplicates.

    $HHLIB_PATH wins (a folder or the file itself), for an installation in a
    place nobody could have guessed; then the bare name, which searches PATH;
    then the known install locations.
    """
    paths = []
    env = os.environ.get("HHLIB_PATH", "").strip().strip('"')
    if env:
        paths.append(os.path.join(env, DLL_NAME) if os.path.isdir(env) else env)
    paths.append(DLL_NAME)
    for pattern in DLL_GLOBS:
        paths.extend(sorted(glob.glob(pattern.format(DLL_NAME))))
    out, seen = [], set()
    for p in paths:
        key = os.path.normcase(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _hhlib():
    """The HHLib handle, or an OSError carrying every path that was tried."""
    if os.name != "nt":
        return ct.CDLL("libhh400.so")
    tried = []
    for path in dll_candidates():
        if os.path.dirname(path):
            _add_dll_dir(os.path.dirname(os.path.abspath(path)))
        try:
            return ct.WinDLL(path)
        except OSError as e:  # noqa: PERF203
            tried.append(f"{path}: {e}")
    bits = 64 if ct.sizeof(ct.c_void_p) == 8 else 32
    raise OSError(
        f"{DLL_NAME} not found -- set the HHLIB_PATH environment variable to "
        f"the folder that holds it.\n"
        f"It comes with PicoQuant's HydraHarp software or UniHarp (HHLib "
        f"v3.0); this is {bits}-bit Python, so it needs the {bits}-bit DLL.\n"
        f"Tried:\n  " + "\n  ".join(tried))


def _declare(lib) -> None:
    """Argument types for every call used here.

    Without these ctypes guesses, and the guess is wrong for the pointer
    arguments on 64-bit Windows: `HH_GetResolution` writes 8 bytes through a
    pointer it was handed as a 32-bit int, which corrupts the stack instead of
    returning a number.
    """
    i, d, p = ct.c_int, ct.c_double, ct.c_char_p
    sigs = {
        "HH_GetLibraryVersion": [p],
        "HH_GetErrorString": [p, i],
        "HH_OpenDevice": [i, p],
        "HH_CloseDevice": [i],
        "HH_Initialize": [i, i, i],
        "HH_GetHardwareInfo": [i, p, p, p],
        "HH_GetSerialNumber": [i, p],
        "HH_GetNumOfInputChannels": [i, ct.POINTER(i)],
        "HH_GetBaseResolution": [i, ct.POINTER(d), ct.POINTER(i)],
        "HH_Calibrate": [i],
        "HH_SetSyncDiv": [i, i],
        "HH_SetSyncCFD": [i, i, i],
        "HH_SetSyncChannelOffset": [i, i],
        "HH_SetInputCFD": [i, i, i, i],
        # Per channel, unlike the sync offset above: (dev, channel, value).
        "HH_SetInputChannelOffset": [i, i, i],
        "HH_SetStopOverflow": [i, i, ct.c_uint],
        "HH_GetSyncRate": [i, ct.POINTER(i)],
        "HH_GetCountRate": [i, i, ct.POINTER(i)],
        "HH_GetWarnings": [i, ct.POINTER(i)],
        "HH_GetWarningsText": [i, p, i],
        "HH_GetFlags": [i, ct.POINTER(i)],
        "HH_StartMeas": [i, i],
        "HH_StopMeas": [i],
        "HH_CTCStatus": [i, ct.POINTER(i)],
        "HH_ReadFiFo": [i, ct.POINTER(ct.c_uint), i, ct.POINTER(i)],
    }
    for name, argtypes in sigs.items():
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = i


def find_devices() -> list:
    """[(index, serial)] for every HydraHarp this PC can open, right now.

    Opening is how you enumerate -- there is no query -- so each device is
    opened and closed again. A device another program is holding does not
    appear.
    """
    lib = _hhlib()
    _declare(lib)
    serial = ct.create_string_buffer(b"", 16)
    found = []
    for idx in range(MAXDEVNUM):
        if lib.HH_OpenDevice(ct.c_int(idx), serial) == 0:
            found.append((idx, serial.value.decode("utf-8", "replace").strip()))
            lib.HH_CloseDevice(ct.c_int(idx))
    return found


class HydraHarpError(RuntimeError):
    """An HHLib call returned a negative status code."""


class HydraHarpHH400:
    """HydraHarp 400 driven as a single-channel photon counter."""

    def __init__(self) -> None:
        self._lib = None
        self._dev = -1
        self.backend = ""           # "hh400" | "sim" | "" when offline
        self.identity = ""
        self.last_error = ""
        self.num_channels = 0
        self.serial = ""
        self.model = ""
        self.base_resolution_ps = 0.0
        self._lock = threading.RLock()
        self._last_rate_read = 0.0
        self._fresh_after = 0.0     # device is settling until this time
        self._sim_position_mm = 0.0

        # -- settings (pushed to the device by apply_settings) ---------------
        self.input_channel = 0          # 0-based, as at the API level
        self.gate_s = 0.1
        self.cfd_level_mv = 50          # APD output is usually a clean NIM-ish
        self.cfd_zerocross_mv = 10      # pulse; 50/10 mV is PicoQuant's default
        self.channel_offset_ps = 0
        self.sync_cfd_level_mv = 50
        self.sync_cfd_zerocross_mv = 10
        self.sync_offset_ps = 0
        self.sync_divider = 1           # must be 1 in T2 mode

    # -- connection ----------------------------------------------------------
    @property
    def is_connected(self) -> bool:
        return self.backend == "sim" or (self._lib is not None and self._dev >= 0)

    def connect(self, interface: str = "hh400", address: str = "") -> bool:
        """Open a device and initialise it in T2 mode. True on success.

        `interface` is "hh400" or "sim"; `address` is the device index (0-7) or
        a serial number, blank meaning "the first one found".
        """
        self.last_error = ""
        if self.is_connected:
            self.disconnect()
        if interface == "sim":
            self.backend = "sim"
            self.identity = "HydraHarp 400 (simulated)"
            self.model, self.serial = "HydraHarp 400 (sim)", "SIM0000"
            self.num_channels = 4
            self.base_resolution_ps = 1.0
            return True
        try:
            self._open(address)
        except Exception as e:  # noqa: BLE001
            self.last_error = str(e)
            self._safe_close()
            return False
        return True

    def _open(self, address: str) -> None:
        lib = _hhlib()
        _declare(lib)

        version = ct.create_string_buffer(b"", 16)
        lib.HH_GetLibraryVersion(version)
        lib_version = version.value.decode("utf-8", "replace").strip()
        if lib_version != LIB_VERSION:
            # Not fatal: v3.0.0.x all share this API. A major-version mismatch
            # is worth saying out loud, because the call signatures move.
            self.last_error = (f"HHLib reports version {lib_version}, this "
                               f"driver was written against {LIB_VERSION}")

        wanted = (address or "").strip()
        serial = ct.create_string_buffer(b"", 16)
        indices = range(MAXDEVNUM)
        if wanted.isdigit() and len(wanted) <= 1:
            indices = [int(wanted)]

        opened = -1
        failures = []
        for idx in indices:
            code = lib.HH_OpenDevice(ct.c_int(idx), serial)
            if code != 0:
                if code != -1:              # -1 is "nothing at this index"
                    failures.append(f"#{idx}: {self._error_text(lib, code)}")
                continue
            found = serial.value.decode("utf-8", "replace").strip()
            if wanted and not wanted.isdigit() and wanted != found:
                lib.HH_CloseDevice(ct.c_int(idx))     # not the one asked for
                continue
            opened, self.serial = idx, found
            break
        if opened < 0:
            detail = ("; " + "; ".join(failures)) if failures else ""
            raise HydraHarpError(
                f"no HydraHarp found{' matching ' + wanted if wanted else ''}"
                f"{detail}. Check USB, that the device is powered, and that no "
                f"other program (HydraHarp software, another Python session) "
                f"has it open.")

        self._lib, self._dev = lib, opened
        self.backend = "hh400"

        # T2: every event time-tagged on its own, no sync signal required.
        self._check(lib.HH_Initialize(ct.c_int(opened), ct.c_int(MODE_T2),
                                      ct.c_int(0)), "Initialize")

        model = ct.create_string_buffer(b"", 24)
        partno = ct.create_string_buffer(b"", 16)
        hwversion = ct.create_string_buffer(b"", 16)
        self._check(lib.HH_GetHardwareInfo(ct.c_int(opened), model, partno,
                                           hwversion), "GetHardwareInfo")
        self.model = model.value.decode("utf-8", "replace").strip()

        n = ct.c_int()
        self._check(lib.HH_GetNumOfInputChannels(ct.c_int(opened), byref(n)),
                    "GetNumOfInputChannels")
        self.num_channels = int(n.value)

        resolution, binsteps = ct.c_double(), ct.c_int()
        if lib.HH_GetBaseResolution(ct.c_int(opened), byref(resolution),
                                    byref(binsteps)) == 0:
            self.base_resolution_ps = float(resolution.value)

        # Calibration is a few seconds and the manual asks for it after every
        # warm-up; doing it on connect is the one moment it is never in the way.
        self._check(lib.HH_Calibrate(ct.c_int(opened)), "Calibrate")
        self.apply_settings()

        self.identity = (f"{self.model} S/N {self.serial} (dev {opened}, "
                         f"{self.num_channels} input channels, T2 mode)")

    def disconnect(self) -> None:
        self._safe_close()
        self.backend = ""
        self.identity = ""

    def _safe_close(self) -> None:
        with self._lock:
            if self._lib is not None and self._dev >= 0:
                try:
                    self._lib.HH_StopMeas(ct.c_int(self._dev))
                except Exception:  # noqa: BLE001
                    pass
                try:
                    self._lib.HH_CloseDevice(ct.c_int(self._dev))
                except Exception:  # noqa: BLE001
                    pass
            self._lib, self._dev = None, -1

    # -- errors --------------------------------------------------------------
    @staticmethod
    def _error_text(lib, code: int) -> str:
        buf = ct.create_string_buffer(b"", 48)
        lib.HH_GetErrorString(buf, ct.c_int(code))
        text = buf.value.decode("utf-8", "replace").strip()
        return f"{text} ({code})" if text else f"error {code}"

    def _check(self, code: int, what: str) -> int:
        if code < 0:
            message = f"HH_{what}: {self._error_text(self._lib, code)}"
            self.last_error = message
            raise HydraHarpError(message)
        return code

    # -- settings ------------------------------------------------------------
    def apply_settings(self) -> None:
        """Push the CFD / offset / divider settings to the device."""
        if self.backend != "hh400":
            return
        lib, dev = self._lib, ct.c_int(self._dev)
        with self._lock:
            # In T2 mode the sync divider must be 1: the divider throws sync
            # events away, and in T2 they are data like any other.
            self._check(lib.HH_SetSyncDiv(dev, ct.c_int(1)), "SetSyncDiv")
            self._check(lib.HH_SetSyncCFD(dev, ct.c_int(self.sync_cfd_level_mv),
                                          ct.c_int(self.sync_cfd_zerocross_mv)),
                        "SetSyncCFD")
            self._check(lib.HH_SetSyncChannelOffset(
                dev, ct.c_int(self.sync_offset_ps)), "SetSyncChannelOffset")
            for ch in range(self.num_channels):
                self._check(lib.HH_SetInputCFD(
                    dev, ct.c_int(ch), ct.c_int(self.cfd_level_mv),
                    ct.c_int(self.cfd_zerocross_mv)), "SetInputCFD")
                self._check(lib.HH_SetInputChannelOffset(
                    dev, ct.c_int(ch), ct.c_int(self.channel_offset_ps)),
                    "SetInputChannelOffset")
        # Nothing read within RATE_SETTLE_S of writing the divider is valid.
        self._fresh_after = time.perf_counter() + RATE_SETTLE_S
        self._last_rate_read = time.perf_counter()

    def calibrate(self) -> None:
        """Re-run the device calibration (a few seconds, blocking)."""
        if self.backend != "hh400":
            return
        with self._lock:
            self._check(self._lib.HH_Calibrate(ct.c_int(self._dev)), "Calibrate")

    @property
    def time_constant(self) -> float:
        """The gate time, under the name the scan engine asks for.

        The scan averages reads for `dwell_s` at each position and warns when
        the dwell is not several `time_constant`s; with a counter that reads
        "several gates per point", which is the right thing to ask.
        """
        return float(self.gate_s)

    @time_constant.setter
    def time_constant(self, seconds: float) -> None:
        self.gate_s = max(ACQTMIN_MS / 1000.0, float(seconds))

    @property
    def filter_slope(self) -> int:
        """0 -- a counter has no output filter. Recorded in the scan metadata."""
        return 0

    def settings_snapshot(self) -> dict:
        """Everything worth saving beside a scan."""
        snap = {
            "model": self.model,
            "serial": self.serial,
            "backend": self.backend,
            "mode": "T2",
            "input_channel": int(self.input_channel),
            "num_channels": int(self.num_channels),
            "gate_s": float(self.gate_s),
            "cfd_level_mV": int(self.cfd_level_mv),
            "cfd_zerocross_mV": int(self.cfd_zerocross_mv),
            "channel_offset_ps": int(self.channel_offset_ps),
            "sync_cfd_level_mV": int(self.sync_cfd_level_mv),
            "sync_cfd_zerocross_mV": int(self.sync_cfd_zerocross_mv),
            "sync_offset_ps": int(self.sync_offset_ps),
            "sync_divider": int(self.sync_divider),
            "base_resolution_ps": float(self.base_resolution_ps),
        }
        try:
            snap["count_rate_cps"] = self.count_rate(fresh=False)
            snap["sync_rate_cps"] = self.sync_rate()
            snap["warnings"] = self.warnings_text()
        except Exception as e:  # noqa: BLE001
            snap["warnings"] = f"(not read: {e})"
        return snap

    def warnings_text(self) -> str:
        """HHLib's own warnings (sync missing, rates too high, ...), or ''.

        Only valid after the rate meters have been read, which is why
        `settings_snapshot` reads them first.
        """
        if self.backend != "hh400":
            return ""
        flags = ct.c_int()
        with self._lock:
            if self._lib.HH_GetWarnings(ct.c_int(self._dev), byref(flags)) < 0:
                return ""
            if flags.value == 0:
                return ""
            text = ct.create_string_buffer(b"", 16384)
            self._lib.HH_GetWarningsText(ct.c_int(self._dev), text, flags)
        return text.value.decode("utf-8", "replace").strip()

    # -- reading -------------------------------------------------------------
    def _wait_settled(self) -> None:
        """Hold out the settling time after Initialize or SetSyncDiv.

        For RATE_SETTLE_S after either of those the meters do not read true
        (PicoQuant's demos sleep the same 400 ms), and a T2 acquisition started
        inside that window counts into a device that is still coming up. Both
        happen on connect and on Apply, so without this the first point of a
        scan started straight afterwards reads low.
        """
        remaining = self._fresh_after - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)

    def _wait_for_fresh_meter(self) -> None:
        """Hold until the rate meters have had a full gate since the last read."""
        self._wait_settled()
        elapsed = time.perf_counter() - self._last_rate_read
        if 0 <= elapsed < RATE_METER_GATE_S:
            time.sleep(RATE_METER_GATE_S - elapsed)
        self._last_rate_read = time.perf_counter()

    def count_rate(self, channel: int = None, fresh: bool = True) -> float:
        """Counts per second on one input channel, from the hardware meter."""
        ch = self.input_channel if channel is None else int(channel)
        if self.backend == "sim":
            if fresh:
                time.sleep(RATE_METER_GATE_S)
            return self._sim_rate()
        if fresh:
            self._wait_for_fresh_meter()
        rate = ct.c_int()
        with self._lock:
            self._check(self._lib.HH_GetCountRate(
                ct.c_int(self._dev), ct.c_int(ch), byref(rate)), "GetCountRate")
        return float(rate.value)

    def sync_rate(self) -> float:
        """Counts per second on the sync input (0 when nothing is connected)."""
        if self.backend == "sim":
            return 0.0
        rate = ct.c_int()
        with self._lock:
            self._check(self._lib.HH_GetSyncRate(ct.c_int(self._dev), byref(rate)),
                        "GetSyncRate")
        return float(rate.value)

    def averaged_rate(self, gate_s: float = None) -> float:
        """Mean of the rate meter over `gate_s`, one sample per 100 ms gate."""
        gate = float(self.gate_s if gate_s is None else gate_s)
        n = max(1, int(math.ceil(gate / RATE_METER_GATE_S)))
        total = 0.0
        for _ in range(n):
            total += self.count_rate(fresh=True)
        return total / n

    def gated_counts(self, gate_s: float = None) -> int:
        """Photons on `input_channel` inside a gate of exactly `gate_s`.

        Runs a T2 acquisition for that long and counts the event records. The
        FIFO is drained in the same loop, because at APD rates it fills in well
        under a second and an overrun silently loses events -- the FIFOFULL flag
        is checked and raises rather than returning a number that is too small.
        """
        gate = float(self.gate_s if gate_s is None else gate_s)
        tacq_ms = int(round(max(ACQTMIN_MS / 1000.0, min(gate, ACQTMAX_MS / 1000.0))
                            * 1000.0))
        if self.backend == "sim":
            time.sleep(min(gate, 1.0))
            mean = self._sim_rate() * gate
            # Poisson, exactly as a real counter would deliver it.
            return int(max(0.0, random.gauss(mean, math.sqrt(max(mean, 1.0)))))

        self._wait_settled()
        lib, dev = self._lib, ct.c_int(self._dev)
        buffer = (ct.c_uint * TTREADMAX)()
        n_actual, flags, ctc = ct.c_int(), ct.c_int(), ct.c_int()
        target = int(self.input_channel)
        counted = 0
        with self._lock:
            self._check(lib.HH_StartMeas(dev, ct.c_int(tacq_ms)), "StartMeas")
            try:
                while True:
                    self._check(lib.HH_GetFlags(dev, byref(flags)), "GetFlags")
                    if flags.value & FLAG_FIFOFULL:
                        raise HydraHarpError(
                            "FIFO overrun: the count rate is too high to read "
                            "out event by event. Use the 'Count rate' channel, "
                            "or lower the light level.")
                    self._check(lib.HH_ReadFiFo(dev, buffer, ct.c_int(TTREADMAX),
                                                byref(n_actual)), "ReadFiFo")
                    if n_actual.value > 0:
                        counted += _count_t2_channel(buffer, n_actual.value, target)
                        continue
                    self._check(lib.HH_CTCStatus(dev, byref(ctc)), "CTCStatus")
                    if ctc.value > 0:       # the acquisition timer expired
                        break
            finally:
                try:
                    lib.HH_StopMeas(dev)
                except Exception:  # noqa: BLE001
                    pass
        return counted

    def read_channel(self, name: str = "Count rate") -> float:
        """One reading of a named channel -- what the scan calls per point."""
        if name == "Counts":
            return float(self.gated_counts())
        if name == "Sync rate":
            return self.sync_rate()
        return self.averaged_rate()

    #: Alias, for symmetry with the lock-in driver this one replaces.
    def read_value(self, parameter: str = "Count rate") -> float:
        return self.read_channel(parameter)

    def snap(self, *parameters):
        """Not available: there are no quadratures to snap on a counter.

        The scan engine only calls this when `record_xyr` is set, which the
        counter build of the scan panel never does.
        """
        raise NotImplementedError(
            "a photon counter has no X/Y/R quadratures -- record 'Counts' or "
            "'Count rate' instead")

    # -- simulator -----------------------------------------------------------
    def set_sim_position(self, position_mm: float) -> None:
        """The scan calls this so the fake signal follows the real geometry."""
        self._sim_position_mm = float(position_mm)

    def _sim_rate(self) -> float:
        """An interferogram in counts: fringes under a Gaussian envelope."""
        x = self._sim_position_mm
        period_mm, width_mm = 0.0025, 0.05
        fringe = math.cos(2.0 * math.pi * x / period_mm)
        envelope = math.exp(-(x / width_mm) ** 2)
        rate = SIM_BASE_RATE * (1.0 + 0.9 * envelope * fringe)
        # Shot noise on a 100 ms gate, carried back to a rate.
        counts = max(rate * RATE_METER_GATE_S, 1.0)
        return max(0.0, random.gauss(rate, math.sqrt(counts) / RATE_METER_GATE_S))


def _count_t2_channel(buffer, n_records: int, channel: int) -> int:
    """Photon records for one input channel in a T2 (v2) buffer.

    Record layout, 32 bits, from PicoQuant's format notes:
        bit 31     special
        bits 30-25 channel
        bits 24-0  time tag
    special = 0 is a photon, and then the channel field is the 0-based input.
    special = 1 marks an overflow (channel 0x3F), a marker (1..15) or a sync
    event (0) -- none of which is a photon on an input channel.
    """
    try:
        import numpy as np
        words = np.frombuffer(buffer, dtype=np.uint32, count=n_records)
        return int(np.count_nonzero(
            ((words >> 31) == 0) & (((words >> 25) & 0x3F) == channel)))
    except ImportError:          # numpy is a hard dependency of the app anyway
        total = 0
        for k in range(n_records):
            word = buffer[k]
            if (word >> 31) == 0 and ((word >> 25) & 0x3F) == channel:
                total += 1
        return total


if __name__ == "__main__":
    hh = HydraHarpHH400()
    found = []
    try:
        found = find_devices()
    except OSError as exc:
        print(exc)
    print("devices:", found or "none")
    hh.connect("hh400" if found else "sim", "")
    print(hh.identity or hh.last_error)
    for position in (0.0, 0.000625, 0.00125):
        hh.set_sim_position(position)
        print(f"{position * 1000:+.3f} um   "
              f"rate {hh.read_channel('Count rate'):.4g} cps   "
              f"counts {hh.read_channel('Counts'):.0f}")
    print(hh.settings_snapshot())
    hh.disconnect()
