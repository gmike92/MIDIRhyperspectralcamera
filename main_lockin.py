"""
Photon-counting acquisition app: SmarAct MCS2 stage + PicoQuant HydraHarp 400.

Step-scans the MCS2 translation stage and counts photons from an APD at every
commanded position, plotting the trace live against position. This is the
`LIA_mcs2` lock-in app with the SR865A replaced by the HydraHarp: same
panel/driver/scan structure, same stage, same plate motors, same saved files,
and no camera worker process to start -- both instruments are polled straight
from the GUI process, and the scan itself runs on one worker thread.

The entry point keeps its name so the shortcuts and run_lockin.bat still work.

    python main_lockin.py                 # real hardware
    python main_lockin.py --simulate       # no hardware; fake stage + fake signal
"""
from __future__ import annotations

import argparse
import sys

from PyQt6.QtWidgets import QApplication

from ui.lockin_scan_panel import DEFAULT_SAVE_DIR
from ui.lockin_window import LockInMainWindow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MCS2 stage + HydraHarp 400 photon-counting step-scan "
                    "acquisition")
    parser.add_argument(
        "--simulate", action="store_true",
        help="Preselect the simulated stage and counter (no hardware needed)")
    parser.add_argument(
        "--save-dir", default=DEFAULT_SAVE_DIR,
        help=f"Default folder for saved scans (default: {DEFAULT_SAVE_DIR})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = QApplication(sys.argv)
    window = LockInMainWindow(save_dir=args.save_dir, simulate=args.simulate)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
