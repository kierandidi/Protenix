"""Bondless CCD inputs must reach native molecule grouping without fake edges."""

import numpy as np
import pytest
from biotite.structure import AtomArray

from protenix.data.core import ccd
from protenix.data.inference.json_to_feature import SampleDictToFeatures


@pytest.mark.parametrize("kind,code", [("ligand", "CCD_ZN"), ("ion", "ZN")])
def test_bondless_ccd_copies_keep_identity_and_charge(monkeypatch, kind, code):
    # Use a tiny CCD entry so the regression needs no external component database.
    component = AtomArray(1)
    component.res_name[:] = "ZN"
    component.atom_name[:] = "ZN"
    component.element[:] = "ZN"
    assert component.bonds is None
    monkeypatch.setattr(ccd, "get_component_atom_array", lambda *a, **kw: component)
    monkeypatch.setattr(
        ccd,
        "get_ccd_ref_info",
        lambda _: {
            "atom_map": {"ZN": 0},
            "coord": np.zeros((1, 3)),
            "charge": np.array([2]),
            "mask": np.ones(1, dtype=int),
        },
    )
    inputs = {
        "sequences": [{kind: {kind: code, "count": 2, "id": ["Z", "Y"]}}],
        "covalent_bonds": [],
    }
    atoms = SampleDictToFeatures(inputs).get_atom_array()
    assert atoms.bonds.as_array().shape == (0, 3)
    assert atoms.bonds.get_atom_count() == 2
    np.testing.assert_array_equal(atoms.chain_id, ["Z", "Y"])
    np.testing.assert_array_equal(atoms.atom_name, ["ZN", "ZN"])
    np.testing.assert_array_equal(atoms.ref_charge, [2, 2])
    assert len(set(atoms.mol_id)) == 2
    assert component.bonds is None  # Do not mutate cached CCD components.
