"""SMILES preprocessing for the CDDD descriptors.

Derived from the CDDD project by Robin Winter (https://github.com/jrwnter/cddd),
Copyright (c) 2018 Jan Robin Winter, MIT License; see the LICENSE file in this directory.

The functions here are taken from that project's ``cddd/preprocessing.py`` and reproduce its
behaviour exactly:
a molecule must reach the encoder in the same form it had during training, or its descriptors are
meaningless. They are copied rather than imported because that module imports TensorFlow at module
level, which is the dependency this calculation is meant to drop; only the functions the VEGA
descriptor calculation actually calls are kept, which is the chain behind ``preprocess_smiles``.

One deliberate change: the original returns ``np.float("nan")`` on failure. That alias was removed
in NumPy 1.24, so on a current NumPy it raises inside the very ``except`` blocks meant to swallow a
bad molecule, turning every unparsable SMILES into a crash. It is written here as ``float("nan")``,
which is the value the original produced.
"""

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.SaltRemover import SaltRemover

# Shared instances, as in the original module.
REMOVER = SaltRemover()
ORGANIC_ATOM_SET = set([5, 6, 7, 8, 9, 15, 16, 17, 35, 53])


def keep_largest_fragment(sml):
    """Return the SMILES of the largest fragment of a multi-fragment SMILES.

    Args:
        sml: SMILES sequence.
    Returns:
        Canonical SMILES sequence of the largest fragment.
    """
    mol_frags = Chem.GetMolFrags(Chem.MolFromSmiles(sml), asMols=True)
    largest_mol = None
    largest_mol_size = 0
    for mol in mol_frags:
        size = mol.GetNumAtoms()
        if size > largest_mol_size:
            largest_mol = mol
            largest_mol_size = size
    return Chem.MolToSmiles(largest_mol)


def remove_salt_stereo(sml, remover):
    """Strip salts and stereochemistry from a SMILES.

    Args:
        sml: SMILES sequence.
        remover: RDKit's SaltRemover object.
    Returns:
        Canonical SMILES sequence without salts and stereochemistry, or nan on failure.
    """
    try:
        sml = Chem.MolToSmiles(remover.StripMol(Chem.MolFromSmiles(sml),
                                                dontRemoveEverything=True),
                               isomericSmiles=False)
        if "." in sml:
            sml = keep_largest_fragment(sml)
    except Exception:
        sml = float("nan")
    return sml


def filter_smiles(sml):
    """Reject molecules outside the range the model was trained on.

    Args:
        sml: SMILES sequence.
    Returns:
        Canonical SMILES sequence, or nan if the molecule is rejected or cannot be parsed.
    """
    try:
        m = Chem.MolFromSmiles(sml)
        logp = Descriptors.MolLogP(m)
        mol_weight = Descriptors.MolWt(m)
        num_heavy_atoms = Descriptors.HeavyAtomCount(m)
        if ((logp > -5) & (logp < 7) &
                (mol_weight > 12) & (mol_weight < 600) &
                (num_heavy_atoms > 3) & (num_heavy_atoms < 50)):
            return Chem.MolToSmiles(m)
        else:
            return float("nan")
    except Exception:
        return float("nan")


def preprocess_smiles(sml):
    """Put a SMILES into the form the translation model was trained on.

    Removes salts and stereochemistry. Molecules that RDKit cannot interpret, and those outside the
    range of the training set, give nan.

    Args:
        sml: SMILES sequence.
    Returns:
        Preprocessed SMILES sequence, or nan.
    """
    new_sml = remove_salt_stereo(sml, REMOVER)
    new_sml = filter_smiles(new_sml)
    return new_sml
