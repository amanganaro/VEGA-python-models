import argparse
import os

import pandas as pd

from cddd_encoder import CdddEncoder
from cddd_preprocessing import preprocess_smiles

# The encoder reads its weights from here, next to this script, so that everything VEGA installs
# stays in its own folder.
#
# This used to be a TensorFlow checkpoint of 635 MB loaded through the cddd package, which pinned
# the calculation to TensorFlow 1.10 and so to Python 3.6. Of that checkpoint, inference used about
# a sixth: the rest was the decoder, the auxiliary feature-prediction head, and two Adam optimizer
# slots for every single weight, none of which takes part in turning a molecule into descriptors.
# What is read now is the encoder alone, 100 MB of plain arrays, and the forward pass is NumPy
# (see cddd_encoder.py). The descriptors agree with the TensorFlow ones to about 1e-07, which is
# the same distance that separates two TensorFlow versions running the original checkpoint.
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "encoder_model", "cddd_encoder.npz")


def main():
    parser = argparse.ArgumentParser(description='Continuous data driven descriptors calculation')
    parser.add_argument('--output', required=True, help='Output directory of files')
    parser.add_argument('--input', required=True, help='CSV smiles file input')
    args = parser.parse_args()

    print("Start calculating cddd descriptors")
    input_df = pd.read_csv(args.input)
    input_df["smiles_preprocessed"] = input_df.smiles.map(preprocess_smiles)

    # Molecules the preprocessing rejected are left out of the calculation and come back as empty
    # descriptors, so that the output keeps one row per input row.
    smiles_list = input_df["smiles_preprocessed"].tolist()
    accepted = [isinstance(value, str) for value in smiles_list]
    accepted_smiles = [value for value in smiles_list if isinstance(value, str)]

    # No filler molecules are added here any more. The encoder pads its own work internally, with
    # empty rows, and returns descriptors that do not depend on how many molecules were submitted
    # with them, in which order, or in which position; cddd_encoder.DEFAULT_BLOCK_SIZE explains
    # what that rests on and tools/check_encoder_determinism.py checks it.
    encoder = CdddEncoder()
    accepted_embedding = encoder.seq_to_emb(accepted_smiles)

    smiles_embedding = [[]] * len(smiles_list)
    position = 0
    for index, is_accepted in enumerate(accepted):
        if is_accepted:
            smiles_embedding[index] = accepted_embedding[position]
            position += 1

    if len(accepted_embedding) > 0:
        embedding_df = pd.DataFrame(
            smiles_embedding,
            columns=['cddd_%d' % (i + 1) for i in range(accepted_embedding.shape[1])])
    else:
        embedding_df = pd.DataFrame(smiles_embedding)

    output_df = pd.concat([input_df.reset_index(drop=True), embedding_df], axis=1)

    for index, row in output_df.iterrows():
        file_path = os.path.join(args.output, "%d.csv" % index)
        row.to_frame().T.to_csv(file_path, index=False)

    print("Finish calculating cddd descriptors")


if __name__ == "__main__":
    main()
