"""Shared fixtures of the classical force field tests: embedded molecules, jittered frames and a two-fragment system."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem


def have_antechamber() -> bool:
    return shutil.which("antechamber") is not None and shutil.which("sqm") is not None


needs_ambertools = pytest.mark.skipif(not have_antechamber(), reason="AmberTools (antechamber, sqm) not on PATH; activate the env")


def molecule(smiles: str, seed: int = 1):
    # An embedded molecule with atom-map numbers (index + 1), like SPICE, plus coordinates.
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    positions = mol.GetConformer().GetPositions()
    for a in mol.GetAtoms():
        a.SetAtomMapNum(a.GetIdx() + 1)
    return Chem.MolToSmiles(mol), [a.GetAtomicNum() for a in mol.GetAtoms()], positions


def jitter(positions, n, scale=0.03, seed=0):
    # Rounded to the 10 decimals extxyz keeps, so reference forces match the stored coordinates.
    g = np.random.default_rng(seed)
    return [np.round(positions + g.normal(scale=scale, size=positions.shape), 10) for _ in range(n)]


def two_fragments(gap: float, perm_seed: int | None = None):
    # Ethanol and ethylamine as two covalent fragments `gap` A apart, optionally atom-shuffled.
    parts = []
    for smi, shift in (("CCO", 0.0), ("CCN", gap)):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        assert AllChem.EmbedMolecule(mol, randomSeed=1) == 0
        AllChem.MMFFOptimizeMolecule(mol)
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            x, y, z = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, (x + shift, y, z))
        parts.append(mol)
    mol = Chem.CombineMols(*parts)
    if perm_seed is not None:
        perm = np.random.default_rng(perm_seed).permutation(mol.GetNumAtoms()).tolist()
        mol = Chem.RenumberAtoms(mol, perm)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(a.GetIdx() + 1)
    return Chem.MolToSmiles(mol), [a.GetAtomicNum() for a in mol.GetAtoms()], mol.GetConformer().GetPositions()
