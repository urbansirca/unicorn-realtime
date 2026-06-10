"""SSVEP smart-remote demo — terminal.

What this shows
---------------
SSVEP is a *continuous* paradigm: the user attends to a flickering target,
the classifier predicts which frequency they're looking at (or None if no
target is clearly winning). This example maps each of the dashboard's 4
default frequencies to an "action" and prints it on a fresh selection.

Setup
-----
1. Start the dashboard backend:   python server.py
   (or: uvicorn server:app --port 8000)
2. Open the dashboard:            http://localhost:5173
3. (Optional, no headset) start the simulator:  python unicorn2lsl_sim.py
4. Run this script:               python examples/ssvep_remote.py

Then either:
  - Open the dashboard's SSVEP tab and look at one of the 4 corners.
  - Or render your own flickering targets at the same frequencies.

Modify ACTIONS to do whatever you want — call an API, control a smart
plug, log to a CSV, post to Slack, etc.
"""
# Make `bci_client` importable when this file is run directly from the
# repo (`python examples/ssvep_remote.py`). The SDK lives at the repo
# root, not in examples/.
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from bci_client import BCIClient

ACTIONS = {
    7.5:  "toggle desk lamp",
    8.57: "mute / unmute system audio",
    10.0: "open inbox",
    12.0: "play / pause music",
}


def main() -> None:
    bci = BCIClient()

    @bci.on_ssvep_select
    def on_select(freq: float) -> None:
        # The dashboard's frequencies come back as floats — match within 0.1 Hz.
        action = next((v for k, v in ACTIONS.items() if abs(k - freq) < 0.1), None)
        print(f"[ssvep] {freq:.2f} Hz  →  {action or 'unmapped'}")

    print("Look at one of the 4 flickering corners on the SSVEP dashboard tab.")
    print("Mapping:")
    for f, a in ACTIONS.items():
        print(f"  {f:>5.2f} Hz  →  {a}")
    print("\nCtrl-C to quit.\n")
    bci.run()


if __name__ == "__main__":
    main()
