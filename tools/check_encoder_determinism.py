"""Check that the CDDD descriptors of a molecule never depend on what is computed alongside it.

This is the property the TensorFlow implementation did not have, and the reason app-cddd.py used
to pad its input with filler molecules up to a multiple of 128 rows: with TensorFlow the same
molecule could come back with descriptors differing by about one unit in the last place depending
on the state the process happened to start in, which was enough to move the output of a model that
votes over its members by up to 0.053.

Every comparison here is bit-exact, not approximate: the descriptors of a molecule must be the
very same float32 values whatever else is encoded with it. The script reports, for each dimension
that could plausibly matter, whether anything changed:

* batch size: the molecule alone, and in batches of 1 to 256 rows, which is what changes the shape
  of the matrices handed to BLAS and so the order in which it sums;
* the other molecules in the batch, and the position of the molecule within it;
* the order of the input list;
* repetition inside one process, and across separate processes, which is where the TensorFlow
  implementation differed from itself.

Run with --threads to repeat the whole check with a fixed number of BLAS threads, and
--child to run the single pass that the cross-process check spawns.

Usage:
    python check_encoder_determinism.py [--smiles-file FILE] [--threads N] [--processes N]
"""

import argparse
import os
import subprocess
import sys

# The thread count has to be set before NumPy is imported, because the BLAS library reads it when
# it is loaded.
if "--threads" in sys.argv:
    _threads = sys.argv[sys.argv.index("--threads") + 1]
    for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                      "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_variable] = _threads

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                "descriptors", "cddd_1_1_0"))
from cddd_encoder import CdddEncoder  # noqa: E402

# Molecules whose descriptors are compared across every arrangement. They are chosen to differ in
# length and in token mix, because the sequence length sets how many steps of the recurrence the
# rounding has to travel through.
PROBES = [
    "CCCC",
    "c1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "COc1cc2c(cc1OC)C1CC(=O)C(CC(C)C)CN1CC2",
    "Clc1ccc(cc1)C(c1ccccc1)N1CCN(CC1)CCOCC(=O)O",
]

# Molecules used to fill the batches around a probe. Two different sets, so that changing the
# company a molecule keeps is itself part of the test.
FILLERS_A = ["CCO", "CCCCO", "c1ccncc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "OCC1OC(O)C(O)C(O)C1O"]
FILLERS_B = ["CCCCCCCC", "Brc1ccccc1", "O=C(N)c1ccccc1", "CN1CCC[C@H]1c1cccnc1", "CCOC(=O)C"]

BATCH_SIZES = [1, 2, 7, 16, 64, 100, 128, 129, 256]


def build_batch(probe, size, fillers, position):
    """Return a list of `size` SMILES holding `probe` at `position`, padded with `fillers`."""
    batch = [fillers[i % len(fillers)] for i in range(size)]
    batch[position] = probe
    return batch


def encode_one(encoder, batch, position):
    """Encode a list and return the descriptors of the row at `position`.

    The encoder is used exactly as the descriptor calculation uses it: nothing about how it splits
    the work is adjusted here, because independence from that is the property under test.
    """
    return encoder.seq_to_emb(batch)[position]


def check_row_uniformity(encoder):
    """Check that a block treats every one of its rows the same way.

    This is the cheapest and sharpest of the checks, and the one that located the problem. A block
    filled with copies of a single molecule has identical input in every row, so the output rows
    have to be identical too: any row that disagrees is one the matrix multiplication computed
    along a different path, and a molecule landing there would get different descriptors purely
    because of where it sat in the list. If this check fails, the block size is wrong for the
    installed BLAS and nothing below it can be made to pass.
    """
    print("== rows within a block ==")
    block = encoder._block_size
    failures = 0
    for probe in PROBES:
        result = encoder.seq_to_emb([probe] * block)
        rows = [i for i in range(block) if not np.array_equal(result[i], result[0])]
        alone = encoder.seq_to_emb([probe])[0]
        if not np.array_equal(alone, result[0]):
            rows.append("alone")
        failures += len(rows)
        if rows:
            gap = float(np.abs(result.astype(np.float64)
                               - result[0].astype(np.float64)).max())
            print("  %-46s DIFFERS on rows %s (max gap %.3e)"
                  % (probe[:44], rows[:8], gap))
        else:
            print("  %-46s all %d rows identical" % (probe[:44], block))
    return failures


def check_arrangements(encoder):
    """Compare each probe's descriptors across batch sizes, neighbours and positions."""
    print("== batch size, neighbours and position ==")
    failures = 0
    for probe in PROBES:
        baseline = encoder.seq_to_emb([probe])[0]
        mismatches = []
        for size in BATCH_SIZES:
            for name, fillers in (("A", FILLERS_A), ("B", FILLERS_B)):
                for position in sorted({0, size // 2, size - 1}):
                    batch = build_batch(probe, size, fillers, position)
                    result = encode_one(encoder, batch, position)
                    if not np.array_equal(result, baseline):
                        gap = float(np.abs(result.astype(np.float64)
                                           - baseline.astype(np.float64)).max())
                        mismatches.append((size, name, position, gap))
        failures += len(mismatches)
        status = "identical" if not mismatches else "DIFFERS in %d of the arrangements" % len(
            mismatches)
        print("  %-46s %s" % (probe[:44], status))
        for size, name, position, gap in mismatches[:5]:
            print("      batch %-4d fillers %s position %-4d max gap %.3e"
                  % (size, name, position, gap))
    return failures


def check_order(encoder, sequences):
    """Check that reversing the input list leaves every molecule's descriptors untouched."""
    print("== order of the input list ==")
    forward = encoder.seq_to_emb(sequences)
    backward = encoder.seq_to_emb(list(reversed(sequences)))[::-1]
    if np.array_equal(forward, backward):
        print("  identical for all %d molecules" % len(sequences))
        return 0
    rows = int((forward != backward).any(axis=1).sum())
    gap = float(np.abs(forward.astype(np.float64) - backward.astype(np.float64)).max())
    print("  DIFFERS on %d of %d molecules, max gap %.3e" % (rows, len(sequences), gap))
    return 1


def check_repeats(encoder, sequences, repeats):
    """Check that repeating the same call inside one process always gives the same answer."""
    print("== repetition inside one process ==")
    first = encoder.seq_to_emb(sequences)
    for index in range(repeats - 1):
        if not np.array_equal(encoder.seq_to_emb(sequences), first):
            print("  DIFFERS at repetition %d" % (index + 2))
            return 1
    print("  identical over %d repetitions" % repeats)
    return 0


def fingerprint(sequences, encoder):
    """Return a hash of the descriptors, cheap to compare between processes."""
    return encoder.seq_to_emb(sequences).tobytes()


def check_processes(script_path, smiles_file, processes, threads):
    """Check that separate processes agree, which is where TensorFlow differed from itself."""
    print("== separate processes ==")
    import hashlib
    digests = []
    for _ in range(processes):
        command = [sys.executable, script_path, "--child", "--smiles-file", smiles_file]
        if threads:
            command += ["--threads", threads]
        output = subprocess.check_output(command, universal_newlines=True)
        digests.append(output.strip().splitlines()[-1])
    unique = sorted(set(digests))
    if len(unique) == 1:
        print("  identical across %d processes (digest %s)" % (processes, unique[0][:16]))
        return 0
    print("  DIFFERS: %d distinct results across %d processes" % (len(unique), processes))
    for digest in unique:
        print("      %s seen %d times" % (digest[:16], digests.count(digest)))
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smiles-file",
                        help="File with one preprocessed SMILES per line, for the list-wide checks")
    parser.add_argument("--threads", help="Fix the number of BLAS threads")
    parser.add_argument("--processes", type=int, default=10,
                        help="How many separate processes to compare")
    parser.add_argument("--repeats", type=int, default=20,
                        help="How many times to repeat the call inside one process")
    parser.add_argument("--child", action="store_true",
                        help="Internal: run one pass and print a digest of the descriptors")
    args = parser.parse_args()

    sequences = PROBES * 30
    if args.smiles_file:
        with open(args.smiles_file) as handle:
            from_file = [line.strip() for line in handle if line.strip()]
        sequences = from_file[:300]

    encoder = CdddEncoder()

    if args.child:
        import hashlib
        print(hashlib.sha256(fingerprint(sequences, encoder)).hexdigest())
        return

    print("NumPy %s, BLAS threads %s, block size %d\n"
          % (np.__version__, args.threads or "default", encoder._block_size))
    failures = check_row_uniformity(encoder)
    failures += check_arrangements(encoder)
    failures += check_order(encoder, sequences)
    failures += check_repeats(encoder, sequences, args.repeats)
    failures += check_processes(os.path.abspath(__file__), args.smiles_file or "",
                                args.processes, args.threads) if args.smiles_file else 0

    print()
    if failures:
        print("RESULT: the descriptors depend on how the input is arranged (%d differences)."
              % failures)
        print("DEFAULT_BLOCK_SIZE in cddd_encoder.py does not suit this machine's BLAS; the")
        print("comment there explains which sizes were found to work and why.")
    else:
        print("RESULT: every arrangement gave bit-identical descriptors.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
