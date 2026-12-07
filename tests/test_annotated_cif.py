import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from biotite.sequence import ProteinSequence
from biotite.structure.io.pdbx import CIFCategory, CIFFile

from protenix.data.constants import ATOM37_ORDER
from protenix.data.core import ccd
from protenix.data.inference.annotated_cif import annotated_cif_to_input_json
from protenix.data.template.template_utils import (
    TemplateFeatures,
    TemplateHitFeaturizer,
)


def test_annotated_cif_resolves_chain_files_and_preserves_disulfide(
    tmp_path, monkeypatch
):
    # This fixture contains only standard amino acids. Keep the unit test independent of a model installation.
    monkeypatch.setattr(ccd, "get_one_letter_code", ProteinSequence.convert_letter_3to1)
    monkeypatch.setattr(ccd, "get_mol_type", lambda _: "protein")
    cif = CIFFile.read(Path(__file__).resolve().parents[1] / "examples/2lwu.cif")
    source = tmp_path / "fixed.cif"
    cif.write(source)
    with pytest.raises(ValueError, match="cyclic"):
        annotated_cif_to_input_json(source)

    # Keep the deposited disulfide, leaving an open backbone.
    links = cif.block["struct_conn"]
    keep = links["conn_type_id"].as_array() == "disulf"
    cif.block["struct_conn"] = CIFCategory(
        {key: col.as_array()[keep] for key, col in links.items()}
    )
    cif.block["template_hits_by_chain_id"] = CIFCategory({"A": ["hits.hhr"]})
    cif.block["msa_paths_by_chain_id"] = CIFCategory({"A": ["query.a3m.gz"]})
    (tmp_path / "hits.hhr").touch()
    with gzip.open(tmp_path / "query.a3m.gz", "wt") as out:
        out.write(">query\nGLC\n")
    cif.write(source)
    job = annotated_cif_to_input_json(source)
    chain = job["sequences"][0]["proteinChain"]
    assert chain["id"] == ["A"]
    assert chain["templatesPath"] == str(tmp_path / "hits.hhr")
    assert chain["unpairedMsa"] == ">query\nGLC\n"
    (bond,) = job["covalent_bonds"]
    assert {bond["position1"], bond["position2"]} == {3, 12}
    assert bond["atom1"] == bond["atom2"] == "SG"

    # Residue offsets survive a sparse crop without changing sequence-relative bond positions.
    sites = cif.block["atom_site"]
    indices = sites["label_seq_id"].as_array(int)
    indices[indices > 6] += 10
    sites["label_seq_id"] = indices
    for field in ("ptnr1_label_seq_id", "ptnr2_label_seq_id"):
        values = cif.block["struct_conn"][field].as_array(int)
        values[values > 6] += 10
        cif.block["struct_conn"][field] = values
    cif.write(source)
    gapped = annotated_cif_to_input_json(source)
    expected = sorted(set(indices))
    assert gapped["sequences"][0]["proteinChain"]["residueIndex"] == expected
    assert gapped["covalent_bonds"] == job["covalent_bonds"]

    cif.block["template_hits_by_chain_id"] = CIFCategory({"B": ["hits.hhr"]})
    cif.write(source)
    with pytest.raises(ValueError, match="chain B"):
        annotated_cif_to_input_json(source)


def test_templates_use_selected_atoms_and_saved_coordinates(tmp_path, monkeypatch):
    monkeypatch.setattr(ccd, "get_one_letter_code", ProteinSequence.convert_letter_3to1)
    monkeypatch.setattr(ccd, "get_mol_type", lambda _: "protein")
    reference = Path(__file__).resolve().parents[1] / "scripts/msa/data/mmcif/102m.cif"
    mirror = tmp_path / "mirror"
    (mirror / "02").mkdir(parents=True)
    with gzip.open(mirror / "02/102m.cif.gz", "wb") as out:
        out.write(reference.read_bytes())
    monkeypatch.setenv("PDB_MIRROR_PATH", str(mirror))
    cif = CIFFile.read(reference)
    sites = cif.block["atom_site"]
    keep = (sites["label_asym_id"].as_array() == "A") & np.isin(
        sites["label_alt_id"].as_array(), [".", "A"]
    )
    sites = CIFCategory({k: v.as_array()[keep] for k, v in sites.items()})
    cif.block["atom_site"] = sites
    if "struct_conn" in cif.block:
        del cif.block["struct_conn"]
    order = np.arange(sites.row_count)[::-1]
    coords = {"idx0": order}
    for i, axis in enumerate("xyz"):
        coords[f"val{i}"] = sites[f"Cartn_{axis}"].as_array(float)[order]
    category = "condition_coordinate_1_atom"
    cif.block[category] = CIFCategory(coords)
    query = tmp_path / "input.cif"
    cif.write(query)
    job = annotated_cif_to_input_json(query, template_dir=tmp_path)
    protein = job["sequences"][0]["proteinChain"]
    (direct,) = json.loads(Path(protein["templatesPath"]).read_text())
    archive_sites = CIFFile.deserialize(direct["mmcif"]).block["atom_site"]
    for key in sites:
        if key.startswith("Cartn_"):
            np.testing.assert_allclose(
                archive_sites[key].as_array(float),
                sites[key].as_array(float),
                atol=0.001,
            )
        else:
            np.testing.assert_array_equal(
                archive_sites[key].as_array(), sites[key].as_array()
            )
    assert (
        direct["queryIndices"]
        == direct["templateIndices"]
        == list(range(len(protein["sequence"])))
    )
    reader = TemplateHitFeaturizer(str(mirror), _zero_center_positions=False)
    (features,) = reader.parse_json_templates([direct], protein["sequence"]).features
    assert features["template_all_atom_masks"].sum() == sites.row_count
    ca = sites["label_atom_id"].as_array() == "CA"
    expected = np.column_stack(
        [sites[f"Cartn_{axis}"].as_array(float)[ca] for axis in "xyz"]
    )
    np.testing.assert_allclose(
        features["template_all_atom_positions"][:, ATOM37_ORDER["CA"]],
        expected,
        atol=0.001,
    )

    # Folds of gapped, fixed structures must not condition unselected query residues.
    selected = [1, 3, 5]
    residue_ids = sites["label_seq_id"].as_array(int)[order] - 1
    keep = np.isin(residue_ids, selected)
    cif.block[category] = CIFCategory({k: v[keep] for k, v in coords.items()})
    cif.write(query)
    cropped = annotated_cif_to_input_json(query, template_dir=tmp_path)["sequences"][0][
        "proteinChain"
    ]
    (direct,) = json.loads(Path(cropped["templatesPath"]).read_text())
    assert direct["queryIndices"] == selected
    (features,) = reader.parse_json_templates([direct], cropped["sequence"]).features
    ca = ATOM37_ORDER["CA"]
    np.testing.assert_array_equal(
        np.flatnonzero(features["template_all_atom_masks"][:, ca]), selected
    )
    np.testing.assert_allclose(
        features["template_all_atom_positions"][selected, ca],
        expected[selected],
        atol=0.001,
    )
    cif.block[category] = CIFCategory(coords)
    cif.block["template_hits_by_chain_id"] = CIFCategory({"A": ["hits.hhr"]})
    (tmp_path / "hits.hhr").touch()
    cif.write(query)
    with pytest.raises(ValueError, match="Both coordinate templates and template hits"):
        annotated_cif_to_input_json(query, template_dir=tmp_path)
    del cif.block["template_hits_by_chain_id"]

    # Sparse backbone annotations can have targets different from atom_site coordinates.
    keep = np.isin(residue_ids, selected) & np.isin(
        sites["label_atom_id"].as_array()[order], ["N", "CA", "C", "O"]
    )
    sparse = {k: v[keep].copy() for k, v in coords.items()}
    sparse["val0"] += 2
    cif.block[category] = CIFCategory(sparse)
    cif.write(query)
    job = annotated_cif_to_input_json(query, template_dir=tmp_path)
    (direct,) = json.loads(
        Path(job["sequences"][0]["proteinChain"]["templatesPath"]).read_text()
    )
    (features,) = reader.parse_json_templates([direct], protein["sequence"]).features
    assert features["template_all_atom_masks"].sum() == keep.sum()
    dense = TemplateFeatures.fix_template_features(
        TemplateFeatures.package_template_features(hit_features=[features]),
        num_res=len(protein["sequence"]),
    )
    assert dense["template_atom_mask"].sum() == keep.sum()
    assert not dense["template_atom_mask"][:, :, 4:].any()
    assert not features["template_all_atom_masks"][:, ATOM37_ORDER["CB"]].any()
    np.testing.assert_allclose(
        features["template_all_atom_positions"][selected, ATOM37_ORDER["CA"], 0],
        expected[selected, 0] + 2,
        atol=0.001,
    )
    sparse["val1"][0] = np.nan
    cif.block[category] = CIFCategory(sparse)
    cif.write(query)
    with pytest.raises(ValueError, match="Partially defined"):
        annotated_cif_to_input_json(query, template_dir=tmp_path)


def test_phosphorylated_template_backbones_keep_the_deposited_ca(tmp_path):
    source = Path(__file__).parent / "data/2w3o_phosphate_backbones.cif"
    direct = {
        "mmcif": source.read_text(),
        "queryIndices": [0, 1],
        "templateIndices": [0, 1],
    }
    reader = TemplateHitFeaturizer(str(tmp_path), _zero_center_positions=False)
    hits = reader.parse_json_templates([direct], "ST").features
    packed = TemplateFeatures.package_template_features(hit_features=hits)
    dense = TemplateFeatures.fix_template_features(packed, num_res=2)
    sites = CIFFile.read(source).block["atom_site"]
    ca = sites["label_atom_id"].as_array() == "CA"
    expected = np.column_stack(
        [sites[f"Cartn_{axis}"].as_array(float)[ca] for axis in "xyz"]
    )
    np.testing.assert_allclose(
        dense["template_atom_positions"][0, :, 1], expected, atol=0.001
    )


def test_d_polypeptide_retains_modified_residue_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(ccd, "get_one_letter_code", lambda code: {"GLY": "G", "DHI": "H"}[code])
    monkeypatch.setattr(ccd, "get_mol_type", lambda _: "protein")
    cif = CIFFile.read(Path(__file__).resolve().parents[1] / "examples/2lwu.cif")
    sites = cif.block["atom_site"]
    keep = sites["label_seq_id"].as_array(int) <= 2
    sites = CIFCategory({key: value.as_array()[keep] for key, value in sites.items()})
    for key in ("label_comp_id", "auth_comp_id"):
        codes = sites[key].as_array(str)
        codes[codes == "HIS"] = "DHI"
        sites[key] = codes
    cif.block["atom_site"] = sites
    del cif.block["struct_conn"]
    cif.block["entity_poly"]["type"] = ["polypeptide(D)"]
    sequence = cif.block["entity_poly_seq"]
    keep = sequence["num"].as_array(int) <= 2
    sequence = CIFCategory({key: value.as_array()[keep] for key, value in sequence.items()})
    sequence["mon_id"] = ["GLY", "DHI"]
    cif.block["entity_poly_seq"] = sequence
    source = tmp_path / "d_chain.cif"
    cif.write(source)
    job = annotated_cif_to_input_json(source)
    (entry,) = job["sequences"]
    protein = entry["proteinChain"]
    assert protein["id"] == ["A"]
    assert protein["sequence"] == "GH"
    assert protein["residueIndex"] == [1, 2]
    assert protein["modifications"] == [{"ptmPosition": 2, "ptmType": "CCD_DHI"}]
    assert not job["covalent_bonds"]
