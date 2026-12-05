"""Export the CDDD encoder weights from the TensorFlow checkpoint into a plain NumPy archive.

This script is run once, by hand, and is the only step of the CDDD descriptor calculation that
still needs TensorFlow. It reads the trained checkpoint (``default_model/model.ckpt``), keeps the
variables that the encoder forward pass actually uses and writes them, together with the token
vocabulary, to a single ``.npz`` file that ``cddd_encoder.py`` reads with NumPy alone.

The checkpoint also holds the decoder, the auxiliary feature-regression head and, for every single
trainable variable, the two Adam optimizer slots used during training. None of that takes part in
the forward pass up to the bottleneck layer, which is all VEGA needs, so none of it is exported.
Run with ``--inventory`` to print what the checkpoint contains and how its size is distributed.

It reads the checkpoint through the checkpoint reader, not by rebuilding the model graph, so it
works both with the TensorFlow 1.10 the model was trained on and with a modern TensorFlow 2: the
checkpoint is in the "v2" format, which both versions read.

The inputs it needs are no longer in the working tree, because nothing else uses them: the
checkpoint under ``default_model`` and the vocabulary under ``cddd/data`` were removed once the
archive had been written, and the archive carries the vocabulary itself. To run this script again,
restore both from the history:

    git checkout 3af8015 -- descriptors/cddd/default_model descriptors/cddd/cddd

Note the path: this directory was called ``descriptors/cddd``, without a version, until the move to
NumPy, so that is where the restored files land and not beside this script. Point --model-dir and
--vocabulary at them:

    python export_encoder_weights.py --model-dir ../../cddd/default_model \
                                     --vocabulary ../../cddd/cddd/data/indices_char.npy

Everything the descriptor calculation does at run time is in cddd_encoder.py and needs none of this.
Run this in its own environment, built from VEGA_cddd_tools.yml beside this script, and not in
VEGA_global_V4: the models have no use for TensorFlow.

Usage:
    python export_encoder_weights.py [--model-dir DIR] [--vocabulary FILE] [--output FILE]
                                     [--inventory]
"""

import argparse
import os

import numpy as np
import tensorflow as tf

# Prefix of every variable of the encoder tower in the checkpoint. The decoder variables live under
# "Decoder/" and the auxiliary feature-prediction head under "Feature_Regression/".
ENCODER_SCOPE = "Encoder"

# Name of the character embedding matrix. It sits at the top level of the checkpoint because
# encoder and decoder share it when, as here, the two vocabularies are the same.
CHAR_EMBEDDING = "char_embedding"

# Number of GRU layers of the encoder. Their sizes are not hard-coded: they are taken from the
# shapes found in the checkpoint, so a differently sized model would export just as well.
NUM_LAYERS = 3

# Name of the vocabulary file inside the cddd package. It maps an integer id to a token and is
# stored as a pickled Python dict, which is why it is converted here into plain arrays: the
# exported archive must be loadable without allow_pickle, and so without executing anything.
VOCABULARY_FILE = os.path.join("cddd", "data", "indices_char.npy")


def gru_variable_names(layer):
    """Return the checkpoint names of the four variables of one encoder GRU layer."""
    scope = "%s/rnn/multi_rnn_cell/cell_%d/gru_cell" % (ENCODER_SCOPE, layer)
    return {
        "layer%d_gates_kernel" % layer: "%s/gates/kernel" % scope,
        "layer%d_gates_bias" % layer: "%s/gates/bias" % scope,
        "layer%d_candidate_kernel" % layer: "%s/candidate/kernel" % scope,
        "layer%d_candidate_bias" % layer: "%s/candidate/bias" % scope,
    }


def encoder_variable_names():
    """Return the mapping from archive key to checkpoint variable name for the whole encoder."""
    names = {CHAR_EMBEDDING: CHAR_EMBEDDING}
    for layer in range(NUM_LAYERS):
        names.update(gru_variable_names(layer))
    names["dense_kernel"] = "%s/dense/kernel" % ENCODER_SCOPE
    names["dense_bias"] = "%s/dense/bias" % ENCODER_SCOPE
    return names


def open_checkpoint(checkpoint_path):
    """Open the checkpoint with whichever reader the installed TensorFlow provides."""
    if hasattr(tf, "train") and hasattr(tf.train, "load_checkpoint"):
        return tf.train.load_checkpoint(checkpoint_path)
    return tf.compat.v1.train.NewCheckpointReader(checkpoint_path)


def print_inventory(reader):
    """Print every variable in the checkpoint with its shape and size, largest first.

    This is what shows where the size of the checkpoint goes: trainable weights on one side,
    optimizer slots ("/optimizer", "/optimizer_1") and the parts of the network that inference
    never runs on the other.
    """
    shapes = reader.get_variable_to_shape_map()
    rows = []
    for name, shape in shapes.items():
        count = int(np.prod(shape)) if shape else 1
        rows.append((count * 4 / 1024 ** 2, name, shape))
    rows.sort(reverse=True)

    total = sum(row[0] for row in rows)
    kept = set(encoder_variable_names().values())
    kept_size = sum(row[0] for row in rows if row[1] in kept)
    print("%d variables, %.1f MB as float32" % (len(rows), total))
    print("of which exported: %d variables, %.1f MB" % (len(kept), kept_size))
    print()
    print("%10s  %-22s %s" % ("MB", "SHAPE", "NAME"))
    for size, name, shape in rows:
        mark = "*" if name in kept else " "
        print("%s %8.2f  %-22s %s" % (mark, size, str(shape), name))
    print()
    print("(* = exported)")


def load_vocabulary(path):
    """Load the token vocabulary and return it as two aligned plain arrays.

    The file on disk maps id to token; the encoder needs the opposite direction, so the arrays are
    returned in token order with the matching ids, which is what the encoder indexes by.
    """
    if not os.path.isfile(path):
        raise IOError("The vocabulary is missing: %s\n"
                      "It left the working tree with the cddd package; this script's docstring "
                      "says how to restore it." % path)
    id_to_token = np.load(path, allow_pickle=True).item()
    tokens = [str(token) for token in id_to_token.values()]
    ids = [int(index) for index in id_to_token.keys()]
    if len(set(tokens)) != len(tokens):
        raise ValueError("The vocabulary maps two ids to the same token")
    return np.array(tokens), np.array(ids, dtype=np.int32)


def export(model_dir, vocabulary_path, output_path, inventory):
    checkpoint_path = os.path.join(model_dir, "model.ckpt")
    reader = open_checkpoint(checkpoint_path)

    if inventory:
        print_inventory(reader)

    shapes = reader.get_variable_to_shape_map()
    arrays = {}
    for key, name in sorted(encoder_variable_names().items()):
        if name not in shapes:
            raise KeyError("The checkpoint has no variable named %r" % name)
        value = np.asarray(reader.get_tensor(name), dtype=np.float32)
        arrays[key] = value
        print("exported %-28s %-18s from %s" % (key, value.shape, name))

    tokens, ids = load_vocabulary(vocabulary_path)
    arrays["vocabulary_tokens"] = tokens
    arrays["vocabulary_ids"] = ids
    print("exported %-28s %d tokens" % ("vocabulary", len(tokens)))

    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir and not os.path.isdir(output_dir):
        os.makedirs(output_dir)
    # Saved uncompressed: the weights are dense float32 and barely compress, while an uncompressed
    # archive is memory-mapped and read far more quickly at every model start-up.
    np.savez(output_path, **arrays)
    size = os.path.getsize(output_path) / 1024 ** 2
    print("\nwrote %s (%.1f MB)" % (output_path, size))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    package_dir = os.path.dirname(here)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=os.path.join(package_dir, "default_model"),
                        help="Directory holding the TensorFlow checkpoint")
    parser.add_argument("--vocabulary", default=os.path.join(package_dir, VOCABULARY_FILE),
                        help="The indices_char.npy of the cddd package")
    parser.add_argument("--output", default=os.path.join(package_dir, "encoder_model",
                                                         "cddd_encoder.npz"),
                        help="Path of the NumPy archive to write")
    parser.add_argument("--inventory", action="store_true",
                        help="Also print every variable of the checkpoint with its size")
    args = parser.parse_args()
    export(args.model_dir, args.vocabulary, args.output, args.inventory)


if __name__ == "__main__":
    main()
