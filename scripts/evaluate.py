"""Stage 6: tune, refit, open the test days, predict, save.

    PYTHONPATH=. python scripts/evaluate.py --rehearsal   # replicate 0
    PYTHONPATH=. python scripts/evaluate.py               # OFFICIAL

Run from the project root. Without --rehearsal this OPENS THE LOCKBOX, which
can be done only once; it refuses to start before the tag protocol-freeze.
After a crash or a bug fix, --resume repeats the predictions from the
signals saved at the opening, without a second one.

Writes data/evaluation/rehearsal/ or data/evaluation/official/ (models,
signals, predictions). It computes no error: that is scripts/analyze.py.
"""

import os

# Before numpy is imported: with one BLAS thread the results do not depend
# on the number of cores.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import sys
import time

from glukoop import evaluation
from glukoop.runner import clock


def main(argv=None):
    parser = argparse.ArgumentParser(description="The final evaluation.")
    parser.add_argument("--rehearsal", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    make = evaluation.rehearsal if args.rehearsal else evaluation.official
    source = make()
    out = evaluation.ROOT / source.mode
    start = time.monotonic()
    evaluation.run(
        source, out, args.resume, say=lambda line: print(line, flush=True)
    )
    print(
        f"{source.mode}: {len(source.jobs)} files in {out}/predictions, "
        f"{clock(time.monotonic() - start)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
