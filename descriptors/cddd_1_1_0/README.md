# Continuous and Data-Driven Descriptors (CDDD)

Computes the 512 CDDD descriptors of a list of SMILES. These descriptors are the input of the VEGA
models that carry `CDDD` in their name.

The descriptors come from the model of the paper "Learning Continuous and Data-Driven Molecular
Descriptors by Translating Equivalent Chemical Representations" by Robin Winter, Floriane
Montanari, Frank Noe and Djork-Arne Clevert, and the weights are the ones published with it. The
original implementation is at <https://github.com/jrwnter/cddd> and is under the MIT license, a
copy of which is in `LICENSE`; `cddd_encoder.py` and `cddd_preprocessing.py` derive from it.

## Running it

```
python app-cddd.py --input molecules.csv --output output_directory
```

The input is a CSV with a `smiles` column. The output directory receives one CSV per input row,
named by its index, holding the original SMILES, its preprocessed form and the columns `cddd_1` to
`cddd_512`. A molecule that RDKit cannot read, or that falls outside the range the model was
trained on, keeps its row but has no descriptors.

The environment is `VEGA_global_V4`, the one the other VEGA python models use. Only NumPy, pandas
and RDKit are needed.

## What is in this directory

| File | |
| --- | --- |
| `app-cddd.py` | Entry point: reads the CSV, preprocesses, encodes, writes one file per molecule. |
| `cddd_preprocessing.py` | Puts a SMILES into the form the model was trained on, and rejects what falls outside it. |
| `cddd_encoder.py` | The encoder itself: character embedding, three GRU layers, one dense layer. |
| `encoder_model/cddd_encoder.npz` | The trained weights and the token vocabulary. |
| `tools/export_encoder_weights.py` | Rebuilds that archive from the original TensorFlow checkpoint. |
| `tools/tf_reference_encoder.py` | Computes descriptors with TensorFlow, to compare against. |
| `tools/VEGA_cddd_tools.yml` | The environment those two scripts run in. Not the one VEGA uses. |

`../../tools/check_encoder_determinism.py` checks that the descriptors of a molecule do not depend
on which molecules are submitted with it.

## Why there is no TensorFlow here

The calculation used to load a 635 MB TensorFlow checkpoint through the `cddd` package, which tied
it to TensorFlow 1.10 and so to Python 3.6. Inference used about a sixth of that file: the rest was
the decoder, the auxiliary feature-prediction head, and two Adam optimizer slots for every weight.
What is read now is the encoder alone, 100 MB of plain arrays, and the forward pass — an embedding
lookup, three GRU layers and a dense layer — is written directly in NumPy.

The descriptors differ from the TensorFlow ones by at most 3.2e-06 and typically 1.3e-07, measured
over 5456 molecules. For scale, two TensorFlow versions running the original checkpoint disagree by
3.5e-06, so this is the rounding of a float32 carried through fifty to eighty steps of a
recurrence, not a difference in the model.

The checkpoint and the `cddd` package are no longer in the working tree; `tools/export_encoder_weights.py`
says how to restore them from the history if the archive ever has to be rebuilt.

The two scripts under `tools/` are the only files left that import TensorFlow. They are ours, for
work done offline and by hand — rebuilding the weight archive, or producing reference values to
check the NumPy encoder against — and nothing VEGA runs uses them. **Do not run them in
`VEGA_global_V4`**, which exists to be as small as the models need: build their own environment,

```
conda env create -f tools/VEGA_cddd_tools.yml
```

which pins the TensorFlow 1.10 and Python 3.6 the checkpoint was produced in. `export_encoder_weights.py`
also needs the checkpoint and the vocabulary restored from the history, as its docstring explains.

## Reproducibility

The same molecule always gets the same descriptors, whatever else is encoded with it. This did not
hold before: `app-cddd.py` used to pad its input with filler molecules up to a multiple of 128
rows, because TensorFlow could otherwise return values differing by one unit in the last place
depending on the state the process started in.

That padding is gone. The encoder instead computes in blocks of a fixed number of rows, filled with
empty rows, which keeps the shape of every matrix multiplication the same no matter what is
submitted. `cddd_encoder.DEFAULT_BLOCK_SIZE` explains why the size matters and how it was chosen;
it depends on the installed BLAS, so `check_encoder_determinism.py` has to pass on any machine this
runs on.
