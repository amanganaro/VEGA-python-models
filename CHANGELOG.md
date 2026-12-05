# Changelog

Notable changes to the models and to the descriptors they share. Every module carries its own
version, so this file is organised by date rather than by a single release number; entries name the
modules they affect.

This file starts on 2026-12-04. Earlier changes are recorded only in the git history.

## Unreleased

### The environment is now VEGA_global_V4, without TensorFlow

`VEGA_global_V3.yml` installed `tensorflow==2.10.0` through pip. Nothing used it: no Python script
of any model imports TensorFlow or Keras, and the string appears nowhere in the model archives
except in that line. It was a leftover of `VEGA_global_V2` — the only code that ever imported
TensorFlow is CDDD, which ran it as 1.10 on Python 3.6 in the separate `VEGA_cddd_V2` environment,
and which has read its weights with NumPy since 1.1.0. The line cost 1.3 GB of the 2.3 GB packed
environment VEGA ships on Windows.

- The line is gone, and so is `pip`, which was there only to carry it. Conda installs pip anyway as
  a dependency of other packages, so nothing is lost.
- The environment is **renamed** `VEGA_global_V3` → `VEGA_global_V4`, in the name of the file and in
  its `name:` field. An environment that is already on disk is never updated — the only check is
  that its interpreter reports a version — so a new name is what makes an installation build the
  smaller environment instead of keeping the old one. It also requires VEGA Core to look for
  `VEGA_global_V4`, and the model archives to carry the renamed file.
- Nothing else changes. The environment resolves to the same package versions as before, down to the
  same BLAS (`libblas` built against MKL 2024.2.2), which is what the descriptors depend on: the
  predictions are unchanged, and no model version is bumped.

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
- **Effect on predictions.** A first measurement on 1500 molecules found no change of class. The
  VEGA regression, run afterwards on the whole training set of every model and on the golden
  dataset, found four: three molecules of `ace-ontox` and one of `bmp-ontox` cross the 0.5
  boundary, out of 575 and 574 molecules respectively. All four sat within 0.02 of the boundary
  and moved by 0.02 to 0.04, that is 7 to 13 votes out of 350; the direction is not systematic
  (`ace-ontox` gains three Active, `bmp-ontox` loses one). Eighteen of the 29 models are identical
  on both datasets; nine others move a probability without changing any class, by at most 0.17
  (`thra-ontox`) and 0.12 (`bsep-ontox`). `dili-bayer` moves by at most 1e-04 on the rounded
  standard deviation, with no change of class or applicability domain, and
  `mitochondrial-dysfunction`, `apical-cardio-tox` and `cardio-tox-multitask` are identical.
- A preprocessing bug was fixed along the way: the original returned `np.float("nan")` on failure,
  an alias removed in NumPy 1.24, which turned every unparsable SMILES into a crash on a current
  NumPy.
- Added `tools/check_encoder_determinism.py`, which verifies that a molecule's descriptors do not
  depend on how the input is arranged. It has to pass on every machine these models are deployed to.
- Removed from the working tree: the TensorFlow checkpoint, the `cddd` package, `setup.py`,
  `MANIFEST.in`, the Dockerfile and the TensorFlow 1.10 environment files.
  `descriptors/cddd_1_1_0/tools/export_encoder_weights.py` says how to restore what it needs from the
  history if the weight archive ever has to be rebuilt.
- The two scripts under `descriptors/cddd_1_1_0/tools/`, the last files that import TensorFlow, now
  carry their own `VEGA_cddd_tools.yml`: TensorFlow 1.10 on Python 3.6, built by hand when one of
  them has to be run. They are offline tools and nothing VEGA runs uses them, so they no longer
  lean on the environment the models share.

Measurements are reported in `descriptors/cddd_1_1_0/VERIFICA-PORTING-NUMPY.md`.

The descriptors feed all 29 models in this repository, so every prediction rests on values that
changed. The Python models themselves keep the versions in their folder names: their code and their
weights are untouched, and a model folder is versioned for what it contains. What changed is the
model as VEGA delivers it, which is the Python model plus the descriptors it is fed: the Java
modules of VEGA-models-human and VEGA-models-other therefore take a new revision, and the
`<Version>` of each model XML is aligned to the version of the module that carries it.

### Environment files

`ppard-ontox_1_0_0` and `pparg-ontox_1_0_0` carried an older `VEGA_global_V3.yml`, with packages
from pip and only upper bounds on their versions; it is now the same file as every other model and
as `descriptors/cddd_1_1_0`, the one the packaged environment is built from. Each folder keeps its
own copy, so that a model can be used on its own, and the copies are meant to stay identical.
`VEGA_global_V2.yml`, used by nothing, is removed from every folder. Predictions do not change.
