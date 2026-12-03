"""03 · Landscape: Steps 1-2.  [kickoff: "03_landscape.py Steps 1-2"]

Step 1 · General description of the sector (volume and growth, technology mix, geography):
    src/step1_general_description.py, outputs in outputs/step1/.  Author: Anahita Karami.
Step 2 · Competitive landscape (concentration, incumbents and entrants, subfields, PEST):
    runs src/step2_competitive_landscape.py when it is in the repository
    (needs the Step 0 outputs of 02_clean.py), outputs in outputs/step2/.

Run from the repository root, after 02_clean.py:
    python src/03_landscape.py            # Step 1 and Step 2
    python src/03_landscape.py --step 1   # only Step 1
    python src/03_landscape.py --step 2   # only Step 2
"""
import argparse
import importlib.util
from pathlib import Path

import step1_general_description

STEP2_SCRIPT = Path(__file__).with_name("step2_competitive_landscape.py")


def run_step2():
    if not STEP2_SCRIPT.is_file():
        print("\nStep 2: src/step2_competitive_landscape.py is not in the repository yet; "
              "add the team's Step 2 code there.")
        return
    spec = importlib.util.spec_from_file_location("step2_competitive_landscape", STEP2_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, choices=[1, 2], help="run only Step 1 or only Step 2")
    args = parser.parse_args()
    if args.step in (None, 1):
        step1_general_description.main()
    if args.step in (None, 2):
        run_step2()
