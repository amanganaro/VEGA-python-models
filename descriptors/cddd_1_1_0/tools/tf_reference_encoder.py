"""Compute CDDD descriptors with TensorFlow, as a reference to check the NumPy encoder against.

This rebuilds the encoder graph the way cddd/models.py builds it in ENCODE mode and restores the
trained checkpoint into it, then writes the descriptors to a .npy file. It exists only to produce
reference values: nothing in the VEGA descriptor calculation uses it.

The graph is written against the TensorFlow 1.x API, reached through tf.compat.v1 when a
TensorFlow 2 is installed, so that the same script can be run both in the old environment the
model was trained and used in and in a modern one. Running it under both is how the 3.5e-06 the
README quotes, the disagreement between two TensorFlow versions on the same checkpoint, was
measured.

VEGA_cddd_tools.yml, beside this script, builds the old one: TensorFlow 1.10 on Python 3.6, the
reference. Build it on its own and not into VEGA_global_V4, which the models keep free of
TensorFlow.

Usage:
    python tf_reference_encoder.py --smiles-file FILE --output FILE [--batch-size N]

The input file holds one already preprocessed SMILES per line.
"""

import argparse
import os

import numpy as np

import tensorflow as tf

if hasattr(tf, "compat") and hasattr(tf.compat, "v1"):
    tf1 = tf.compat.v1
    tf1.disable_eager_execution()
else:
    tf1 = tf

# Sizes of the three stacked GRU layers and of the bottleneck, as recorded in hparams.json.
CELL_SIZES = [512, 1024, 2048]
EMBEDDING_SIZE = 512
CHAR_EMBEDDING_SIZE = 32

# Same tokenizer constants as the encoder under test; repeated here so the two implementations are
# compared on the model, not on a shared helper that could hide a mistake in both.
REGEX_SML = r'Cl|Br|[#%\)\(\+\-1032547698:=@CBFIHONPS\[\]cionps]'


def build_graph(vocabulary_size):
    """Build the encoder graph with the variable names used in the checkpoint."""
    input_seq = tf1.placeholder(tf.int32, [None, None], name="input_seq")
    input_len = tf1.placeholder(tf.int32, [None], name="input_len")

    char_embedding = tf1.get_variable("char_embedding",
                                      [vocabulary_size, CHAR_EMBEDDING_SIZE])
    encoder_emb_inp = tf1.nn.embedding_lookup(char_embedding, input_seq)

    with tf1.variable_scope("Encoder"):
        cells = [tf1.nn.rnn_cell.GRUCell(size) for size in CELL_SIZES]
        cell = tf1.nn.rnn_cell.MultiRNNCell(cells)
        _, encoder_state = tf1.nn.dynamic_rnn(cell,
                                              encoder_emb_inp,
                                              sequence_length=input_len,
                                              dtype=tf.float32,
                                              time_major=False)
        emb = tf1.layers.dense(tf1.concat(encoder_state, axis=1), EMBEDDING_SIZE)
    encoded_seq = tf.tanh(emb)
    return input_seq, input_len, encoded_seq


def load_vocabulary(package_dir):
    """Load the token-to-id mapping from the cddd package data."""
    path = os.path.join(package_dir, "cddd", "data", "indices_char.npy")
    id_to_token = np.load(path, allow_pickle=True).item()
    return {str(token): int(index) for index, token in id_to_token.items()}


def tokenize(sequence, vocabulary):
    """Turn one SMILES into the list of token ids, framed by the start and end tokens."""
    import re
    tokens = re.findall(REGEX_SML, sequence)
    return ([vocabulary['<s>']] + [vocabulary[token] for token in tokens]
            + [vocabulary['</s>']])


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    package_dir = os.path.dirname(here)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smiles-file", required=True,
                        help="File with one preprocessed SMILES per line")
    parser.add_argument("--output", required=True, help="Path of the .npy file to write")
    parser.add_argument("--model-dir", default=os.path.join(package_dir, "default_model"))
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    with open(args.smiles_file) as handle:
        sequences = [line.strip() for line in handle if line.strip()]

    vocabulary = load_vocabulary(package_dir)
    input_seq, input_len, encoded_seq = build_graph(len(vocabulary))
    saver = tf1.train.Saver()

    config = tf1.ConfigProto(device_count={'GPU': 0})
    with tf1.Session(config=config) as session:
        saver.restore(session, os.path.join(args.model_dir, "model.ckpt"))
        blocks = []
        for start in range(0, len(sequences), args.batch_size):
            batch = sequences[start:start + args.batch_size]
            tokenized = [tokenize(sequence, vocabulary) for sequence in batch]
            lengths = np.array([len(ids) for ids in tokenized], dtype=np.int32)
            max_length = int(lengths.max())
            padded = np.full((len(tokenized), max_length), vocabulary['</s>'], dtype=np.int32)
            for row, ids in enumerate(tokenized):
                padded[row, :len(ids)] = ids
            blocks.append(session.run(encoded_seq,
                                      {input_seq: padded, input_len: lengths}))

    descriptors = np.concatenate(blocks) if len(blocks) > 1 else blocks[0]
    np.save(args.output, descriptors)
    print("wrote %s with shape %s" % (args.output, descriptors.shape))


if __name__ == "__main__":
    main()
