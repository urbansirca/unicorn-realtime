"""P300 menu demo — terminal.

What this shows
---------------
P300 is *discrete and event-driven*: you don't get a stream of predictions,
you get one selection per "round" (after ~5–20 flashes). This example
maps each of the 4 buttons to an action and prints it whenever a
selection completes.

Important: the dashboard's P300 tab drives the flash schedule itself.
This script doesn't render any UI — it only listens for the result.

Setup
-----
1. Start the dashboard backend:        python server.py
2. Open the dashboard:                 http://localhost:5173
3. (No headset?) start the simulator:  python unicorn2lsl_sim.py
4. Calibrate P300:                     "P300" tab → "Start calibration"
                                       (smoke test = 1 trial/target first).
5. Run this script:                    python examples/p300_menu.py
6. Back in the dashboard:              "P300" tab → "Start selection".
                                       Attend to the button matching
                                       the action you want.

Try this
--------
- Replace `ACTIONS` with HTTP calls (control a smart bulb, post to Slack).
- Chain selections into a multi-step menu (first selection picks category,
  second picks item).
- Increase rounds-per-selection on the dashboard for more reliable picks
  (more flashes = more averaging = higher accuracy, slower selection).
"""
# Make `bci_client` importable when this file is run directly from the
# repo (`python examples/p300_menu.py`).
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from bci_client import BCIClient


ACTIONS = {
    0: "Order coffee",
    1: "Set 7am alarm",
    2: "Text: 'on my way'",
    3: "Turn off the lights",
}


def main() -> None:
    bci = BCIClient()

    @bci.on_p300_select
    def on_pick(target_id: int) -> None:
        action = ACTIONS.get(target_id, "unmapped")
        print(f"\n[p300] button {target_id + 1}  →  {action}\n")

    print("Open the dashboard's P300 tab and click 'Start selection'.")
    print("Mapping:")
    for tid, a in ACTIONS.items():
        print(f"  button {tid + 1}  →  {a}")
    print("\nCtrl-C to quit.\n")
    bci.run()


if __name__ == "__main__":
    main()
