# VEGA python models

The QSAR models that VEGA runs through a Python interpreter, and the molecular descriptors they
are built on.

## Layout

| | |
| --- | --- |
| `descriptors/cddd_1_1_0/` | Computes the 512 CDDD descriptors from SMILES. Every model here takes them as input. |
| `<model>_<version>/` | One model each, the version in the folder name (`ace-ontox_1_0_0`). |
| `tools/` | Checks that are not part of any single model. |

Each model folder holds an `app-<name>.py` entry point, the trained model it loads, and the conda
environment file it runs under, `VEGA_global_V3.yml`. A model reads a CSV of descriptors and writes
its predictions; it does not compute descriptors itself.

The environment file is the same in every folder and in `descriptors/cddd_1_1_0/`, and it must stay
so: VEGA creates `VEGA_global_V3` from whichever folder needs it first, and the packaged environment
VEGA ships on Windows is built from this file. Each folder keeps its own copy so that a model can be
used on its own; a change to the environment goes to every copy.

Every module carries its own version, so the repository has no single released state: it gets
neither tags nor a `release` branch, and the released set is recorded by `VegaModels-All`.

## Running a model

First compute the descriptors, then feed them to the model:

```
python descriptors/cddd_1_1_0/app-cddd.py --input molecules.csv --output descriptor_dir
python ace-ontox_1_0_0/app-ace-ontox.py --input descriptors.csv --output predictions.csv
```

`descriptors/cddd_1_1_0/README.md` describes the input and output formats. All models but one take
`--input` and `--output`; `dili-bayer` takes the two paths as positional arguments.

## Reproducibility of the descriptors

All 29 models take CDDD descriptors as input, so anything that moves a descriptor moves every
prediction in this repository. This section is about keeping that from happening by accident.

### The problem

A molecule must always get the same descriptors. That sounds automatic and is not: the encoder is a
recurrent network evaluated in float32, and the last bit of a float32 depends on the order in which
the products are summed. Linear algebra libraries do not fix that order. They choose how to split a
matrix into panels, and how to spread those panels over CPU threads, from the **shape** of the
matrix. Hand them a different shape and they sum in a different order.

That matters because molecules are rows of the matrix. If the matrix is as tall as the list of
molecules submitted, then the same molecule submitted alone, in a batch of seven, or in a batch of
two hundred, travels three different code paths and can come back with values differing by about
1e-06. Small, but enough to change a prediction: on a model that votes over 350 trees, measured
shifts reached 16 votes.

The TensorFlow implementation had a version of this problem and worked around it by padding the
input with filler molecules up to a multiple of 128 rows.

### The solution

The encoder always multiplies matrices of exactly **16 rows**, whatever it was asked to encode.
Fewer molecules than that, and the remaining rows are empty rows, discarded afterwards; more, and
the work is cut into several blocks of 16. The library therefore always sees the same shape, makes
the same choices, and sums in the same order.

This is sound because row `i` of a matrix product depends only on row `i` of the left operand: the
empty rows cannot reach the molecules, and with the shape pinned neither can the other molecules.
What a molecule gets back is settled by its own tokens alone. Empty rows are also simpler than
filler molecules: they need not survive the preprocessing, and they need not be identified by
position afterwards.

The size is not a tuning knob. It was chosen because 16 rows are too few for the library to split
across threads, so the result does not change with the number of cores. `tools/check_encoder_determinism.py`
verifies the property directly, by encoding a block of copies of one molecule and requiring every
output row to be bit-identical, and then checking batch sizes, positions, list order, repeated calls
and separate processes.

### What depends on the math library, and what to watch for

The guarantee above is that **one installation always answers the same way**. It is not that two
different machines produce identical values, which was never true of the TensorFlow implementation
either. Three things are worth knowing before installing this anywhere new.

**The library is not chosen by the environment file.** `VEGA_global_V3.yml` names `numpy` and
`pytorch`, not a BLAS. Conda resolves one, and which one depends on the rest of the environment:
here it is Intel MKL, pulled in as a dependency of `pytorch`. Without `pytorch` the same file would
most likely bring OpenBLAS instead, whose kernels have a different geometry. The version is not
pinned either, so installing the file again later can produce a different one.

**It also changes with the operating system and the processor.** MKL exists for Windows and Linux
on x86-64 only: on Apple Silicon there is no MKL at all and conda installs Accelerate or OpenBLAS
instead, and on macOS with Intel chips MKL has been frozen for years. On AMD processors MKL runs,
but it recognises the chip as not being Intel and may take a more conservative path. Even between
two Intel machines it chooses between SSE, AVX2 and AVX-512 kernels according to what it finds.
Each of those choices changes the descriptors in their last digits.

Pinning `mkl` in the environment file is therefore not the way out: it would make the environment
impossible to install on Apple Silicon, and it still would not pin the code path.

**The block size was verified against this, not assumed — but on one machine.** 16 rows came back
uniform on every MKL code path tried and from 1 to 12 threads, on Windows with an Intel CPU. The
behaviour that made the problem visible — panels of six rows, with a remainder of two summed
differently — belongs to MKL's AVX2 kernels, so it is the geometry of those kernels rather than a
law of matrix multiplication. Sixteen is the conservative choice that held everywhere it was tried,
and it has not been tried on Apple Silicon, on AMD, or against OpenBLAS.

The practical rule: **run `tools/check_encoder_determinism.py` on any machine these models are
deployed to**, and again after changing the CPU, NumPy or the BLAS. If it ever fails,
`DEFAULT_BLOCK_SIZE` in `descriptors/cddd_1_1_0/cddd_encoder.py` is the value to revisit; its comment
records which sizes were measured and why. Should identical values across different machines ever be
required, `MKL_CBWR=AVX2` pins the code path, at no cost that could be measured here — but only for
as long as the BLAS is MKL.

`descriptors/cddd_1_1_0/VERIFICA-PORTING-NUMPY.md` reports the measurements behind all of this.
