"""CDDD encoder: the forward pass that turns a SMILES string into its 512 descriptors.

Derived from the CDDD project by Robin Winter (https://github.com/jrwnter/cddd),
Copyright (c) 2018 Jan Robin Winter, MIT License; see the LICENSE file in this directory.

This is a NumPy re-implementation of the encoding half of the CDDD translation model, the only
half VEGA uses. The original runs on TensorFlow 1.10, which pins the whole descriptor calculation
to an old Python and a large dependency; the arithmetic it performs, however, is a character
embedding, three stacked GRU layers and one dense layer, which NumPy expresses directly. The
weights come from ``encoder_model/cddd_encoder.npz``, written once by
``tools/export_encoder_weights.py`` from the trained checkpoint.

The formulas below mirror TensorFlow 1.10 exactly, down to the order of the operations, so that the
descriptors stay the same to within float32 rounding:

* ``tf.nn.rnn_cell.GRUCell`` computes ``[r, u] = sigmoid(concat(x, h) @ gates_kernel + gates_bias)``
  with ``r`` the first half of the result and ``u`` the second, then
  ``c = tanh(concat(x, r * h) @ candidate_kernel + candidate_bias)`` and ``h' = u * h + (1 - u) * c``.
  Note that ``u`` weights the *old* state, the opposite of the convention used by some other
  frameworks.
* ``tf.nn.dynamic_rnn`` called with ``sequence_length`` freezes the state of a sequence once it is
  over: past that point the state is carried through unchanged and the emitted output is zero. The
  descriptors are read from the frozen final state, so whatever padding follows a sequence cannot
  reach them.
* The bottleneck is ``tanh(concat(state_0, state_1, state_2) @ dense_kernel + dense_bias)``. The
  dropout and the Gaussian noise that appear in the model definition are applied only while
  training and are absent here, exactly as they are absent in the original inference path.

Descriptors computed here differ from the TensorFlow ones in the last digits of the float32, by at
most 3.8e-06 and typically 1.3e-07 over the test set. That is the size of the disagreement between
two TensorFlow versions running this very checkpoint, 3.5e-06, so it is the rounding of a float32
carried through fifty to eighty steps of a recurrence rather than a difference in the model.

Unlike the TensorFlow implementation, this one always returns the same descriptors for the same
molecule: see DEFAULT_BLOCK_SIZE for what that required and why.
"""

import os
import re

import numpy as np

# Regular expression that splits a SMILES string into the tokens of the model's vocabulary. Copied
# verbatim from REGEX_SML in cddd/input_pipeline.py: the two-letter atoms come first so that "Cl"
# and "Br" are preferred over the single characters they begin with.
REGEX_SML = r'Cl|Br|[#%\)\(\+\-1032547698:=@CBFIHONPS\[\]cionps]'

# Tokens that mark the beginning and the end of a sequence. The end token doubles as the padding
# token, as in the original input pipeline.
START_TOKEN = '<s>'
END_TOKEN = '</s>'

# Number of stacked GRU layers of the encoder.
NUM_LAYERS = 3

# Number of rows handed to the linear algebra at once. Every block has exactly this many rows: a
# shorter one is filled up with empty rows that are thrown away afterwards.
#
# The size of the block is fixed because the descriptors of a molecule must not depend on what is
# computed next to it. NumPy multiplies matrices through BLAS, which chooses how to split and
# accumulate the products from the shape of the matrices; a block of 7 rows and one of 256 can
# therefore sum the same products in a different order and return values that differ by about one
# unit in the last place of a float32. Measured on this model, letting the block follow the input
# moved a molecule's descriptors by up to 1.1e-06 depending on how many molecules were submitted
# with it and in which order.
#
# Row i of a matrix product depends only on row i of the left operand, so the filler rows cannot
# alter the molecules; and with the number of rows pinned, neither can the other molecules. This is
# also why the filler is empty rows rather than the real molecule app-cddd.py used to pad with:
# nothing has to survive the preprocessing, and nothing has to be discarded by position afterwards.
#
# Pinning the number of rows is necessary but not sufficient, and the value 16 is not arbitrary.
# The BLAS this environment installs is Intel MKL, which pytorch brings in, and the behaviour below
# was measured against its AVX2 kernels on an Intel Core i7-1255U. Those kernels multiply in panels
# of six rows and finish the remainder with separate code that does not sum in the same order: a
# block whose row count leaves a remainder of two returns different values for its last two rows
# than for the others, with identical input. Sizes of 8, 20 and 32 all fail that way, while 4, 12,
# 16, 24 and 48 do not. On top of that, a large block is split across CPU threads and each chunk
# then has its own remainder: 64 rows is safe on one thread but splits into two chunks of 32 on
# four, and so fails. A block of 16 rows is small enough never to be split, whatever the number of
# threads, which is why it holds from 1 to 12 threads where 64 does not.
#
# That geometry belongs to the kernels in use, not to matrix multiplication: forcing MKL onto its
# SSE or its portable path (MKL_CBWR) makes 8, 32 and 64 uniform as well. Sixteen rows were uniform
# on every path and thread count tried, which is why the size is chosen small rather than fast.
#
# So these are properties of the installed BLAS and of the CPU, not promises of NumPy, and they are
# checked rather than assumed: tools/check_encoder_determinism.py verifies that every row of a
# block comes back identical, and has to be run again whenever the machine, the CPU, NumPy or the
# BLAS changes. What it guarantees is that one installation always answers the same way; it does
# not make two different machines agree, and neither did the TensorFlow implementation.
#
# The size also happens to be a good compromise for speed: a block is computed in full even when it
# holds a single molecule, so 16 rows waste little on a lone molecule (0.49 s against 1.41 s for a
# block of 64) while staying within 20% of the best measured throughput on long lists.
DEFAULT_BLOCK_SIZE = 16

# Default location of the exported weights, next to this module.
DEFAULT_WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "encoder_model", "cddd_encoder.npz")


def _sigmoid(x):
    """Logistic function on float32, matching the one TensorFlow applies to the GRU gates."""
    # exp overflows to infinity for inputs below about -88, where the result underflows to exactly
    # zero, which is the correct value; the warning this raises is therefore silenced rather than
    # avoided, so that the expression stays the one TensorFlow evaluates.
    with np.errstate(over='ignore'):
        return (1.0 / (1.0 + np.exp(-x, dtype=np.float32))).astype(np.float32, copy=False)


class CdddEncoder(object):
    """The trained CDDD encoder, ready to turn preprocessed SMILES into descriptors."""

    def __init__(self, weights_path=DEFAULT_WEIGHTS_PATH, block_size=DEFAULT_BLOCK_SIZE):
        """Load the exported weights.

        Args:
            weights_path: Path of the .npz archive written by tools/export_encoder_weights.py.
            block_size: Number of rows computed at once. Changing it changes the descriptors in
                the last digits, so it is part of the definition of the calculation rather than a
                tuning knob: see DEFAULT_BLOCK_SIZE.
        """
        if not os.path.isfile(weights_path):
            raise IOError("The CDDD encoder weights are missing: %s" % weights_path)
        # allow_pickle stays off: the archive holds only plain arrays, so loading it cannot run
        # any code.
        with np.load(weights_path, allow_pickle=False) as archive:
            self._char_embedding = archive["char_embedding"]
            self._layers = [
                (archive["layer%d_gates_kernel" % i],
                 archive["layer%d_gates_bias" % i],
                 archive["layer%d_candidate_kernel" % i],
                 archive["layer%d_candidate_bias" % i])
                for i in range(NUM_LAYERS)
            ]
            self._dense_kernel = archive["dense_kernel"]
            self._dense_bias = archive["dense_bias"]
            tokens = archive["vocabulary_tokens"]
            ids = archive["vocabulary_ids"]
        self._vocabulary = {str(token): int(index) for token, index in zip(tokens, ids)}
        if block_size < 1:
            raise ValueError("block_size must be at least 1")
        self._block_size = int(block_size)
        self.embedding_size = int(self._dense_bias.shape[0])

    def _tokenize(self, sequence):
        """Turn one SMILES string into the list of token ids the model expects.

        Characters outside the vocabulary are dropped by the regular expression itself, which is
        what the original tokenizer does as well.
        """
        tokens = re.findall(REGEX_SML, sequence)
        ids = [self._vocabulary[token] for token in tokens]
        return [self._vocabulary[START_TOKEN]] + ids + [self._vocabulary[END_TOKEN]]

    def _encode_block(self, sequences):
        """Encode one block of SMILES strings, at most block_size of them, into their descriptors.

        The block is always computed at its full width: the rows left over are given a length of
        zero, which freezes their state at the start, and are dropped from the result.
        """
        tokenized = [self._tokenize(sequence) for sequence in sequences]
        lengths = np.zeros(self._block_size, dtype=np.int32)
        lengths[:len(tokenized)] = [len(ids) for ids in tokenized]
        # At least one step, so that a block holding nothing but filler rows still has a shape.
        max_length = max(1, int(lengths.max()))
        padding_id = self._vocabulary[END_TOKEN]
        padded = np.full((self._block_size, max_length), padding_id, dtype=np.int32)
        for row, ids in enumerate(tokenized):
            padded[row, :len(ids)] = ids

        activations = self._char_embedding[padded]
        states = []
        for gates_kernel, gates_bias, candidate_kernel, candidate_bias in self._layers:
            activations, final_state = self._run_gru_layer(
                activations, lengths, gates_kernel, gates_bias, candidate_kernel, candidate_bias)
            states.append(final_state)

        bottleneck = np.matmul(np.concatenate(states, axis=1), self._dense_kernel)
        bottleneck += self._dense_bias
        return np.tanh(bottleneck, dtype=np.float32)[:len(tokenized)]

    @staticmethod
    def _run_gru_layer(inputs, lengths, gates_kernel, gates_bias, candidate_kernel, candidate_bias):
        """Run one GRU layer over a batch of padded sequences.

        Returns the per-step outputs, zeroed past the end of each sequence, and the final state of
        each sequence. Running the layers one after the other, rather than one time step of the
        whole stack at a time as TensorFlow's MultiRNNCell does, gives the same result: past the
        end of a sequence every layer holds its state frozen, so the zeros a finished layer feeds
        to the next one are never read.
        """
        batch_size, time_steps, _ = inputs.shape
        units = int(candidate_bias.shape[0])
        state = np.zeros((batch_size, units), dtype=np.float32)
        outputs = np.zeros((batch_size, time_steps, units), dtype=np.float32)

        for step in range(time_steps):
            step_input = inputs[:, step, :]
            gate_inputs = np.matmul(np.concatenate([step_input, state], axis=1), gates_kernel)
            gate_inputs += gates_bias
            gates = _sigmoid(gate_inputs)
            reset_gate, update_gate = np.split(gates, 2, axis=1)
            candidate = np.matmul(
                np.concatenate([step_input, reset_gate * state], axis=1), candidate_kernel)
            candidate += candidate_bias
            candidate = np.tanh(candidate, dtype=np.float32)
            new_state = update_gate * state + (1.0 - update_gate) * candidate

            # Sequences that are already over keep the state they had: this is what dynamic_rnn
            # does when it is given sequence_length, and it is why the padding cannot alter the
            # descriptors.
            running = (step < lengths)[:, None]
            state = np.where(running, new_state, state)
            outputs[:, step, :] = np.where(running, state, 0.0)

        return outputs, state

    def seq_to_emb(self, sequences):
        """Compute the descriptors of a list of preprocessed SMILES strings.

        The descriptors of a molecule do not depend on the other molecules passed with it, on their
        order, or on how many there are.

        Args:
            sequences: A single SMILES string, or a list of them. They must already have gone
                through preprocess_smiles: this method does not filter anything out.
        Returns:
            A float32 array with one row of descriptors per input sequence, in the same order. An
            empty input gives an empty array.
        """
        if isinstance(sequences, str):
            sequences = [sequences]
        sequences = list(sequences)
        if not sequences:
            return np.zeros((0, self.embedding_size), dtype=np.float32)

        blocks = [self._encode_block(sequences[start:start + self._block_size])
                  for start in range(0, len(sequences), self._block_size)]
        return blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
