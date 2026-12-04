# Changelog

Notable changes to the models and to the descriptors they share. Every module carries its own
version, so this file is organised by date rather than by a single release number; entries name the
modules they affect.

This file starts on 2026-12-04. Earlier changes are recorded only in the git history.

## Unreleased

### CDDD descriptors 1.1.0: encoder moved from TensorFlow to NumPy

The descriptors no longer use TensorFlow. The encoder — a character embedding, three GRU layers and
a dense layer — is now evaluated directly in NumPy, reading weights exported once from the trained
checkpoint.

The directory is now versioned like the models, `descriptors/cddd_1_1_0`, where it used to be
`descriptors/cddd` with no version at all. **The path changed, so VEGA has to be pointed at the new
one.** The number is a minor bump because the descriptor values change, even though no release
before this one carried a number.

- **Model size** down from 635 MB to 100 MB. Inference used about a sixth of the checkpoint: the
  rest was the decoder, the auxiliary feature-prediction head, and two Adam optimizer slots for
  every weight.
- **Dependencies** reduced to NumPy, pandas and RDKit. The descriptors now run under
  `VEGA_global_V3`, the environment the models already use, instead of a dedicated Python 3.6
  environment with TensorFlow 1.10. RDKit 2023.03 was verified to preprocess 5767 molecules into
  exactly the same SMILES as RDKit 2021.03.
- **Descriptor values** differ from the TensorFlow ones by at most 3.2e-06, typically 1.3e-07, over
  5456 molecules. For scale, two TensorFlow versions running the original checkpoint disagree by
  3.5e-06, so this is float32 rounding carried through the recurrence rather than a change of model.
- **Reproducibility.** The same molecule now always gets the same descriptors, whatever is encoded
  alongside it. The encoder multiplies matrices of a fixed number of rows, padded with empty rows,
  which keeps the shape handed to the BLAS constant; the filler molecules `app-cddd.py` used to add
  up to a multiple of 128 rows are gone. See the README for what this rests on and for the caveats
  about the installed math library.
- **Speed.** 44 molecules end to end: 2.5 s against 24.6 s. Model load: 0.13 s against about 4.7 s.
  On long lists the NumPy encoder is slower, 226 s against about 90 s for 5456 molecules.
- **Effect on predictions**, measured on 1500 molecules: no class changed for `ace-ontox`, whose
  probability moved on 37 molecules by 1 to 16 votes out of 350; `dili-bayer` moved by at most
  1.2e-06 on outputs spanning [0, 1]; `mitochondrial-dysfunction` was byte-identical, applicability
  domain included.
- A preprocessing bug was fixed along the way: the original returned `np.float("nan")` on failure,
  an alias removed in NumPy 1.24, which turned every unparsable SMILES into a crash on a current
  NumPy.
- Added `tools/check_encoder_determinism.py`, which verifies that a molecule's descriptors do not
  depend on how the input is arranged. It has to pass on every machine these models are deployed to.
- Removed from the working tree: the TensorFlow checkpoint, the `cddd` package, `setup.py`,
  `MANIFEST.in`, the Dockerfile and the TensorFlow 1.10 environment files.
  `descriptors/cddd_1_1_0/tools/export_encoder_weights.py` says how to restore what it needs from the
  history if the weight archive ever has to be rebuilt.

Measurements are reported in `descriptors/cddd_1_1_0/VERIFICA-PORTING-NUMPY.md`.

The descriptors feed all 29 models in this repository and their values change in the last digits,
but the models keep the versions they had: the predictions were measured not to change, beyond a
voting model moving a probability by a few votes out of 350 without altering any class.
