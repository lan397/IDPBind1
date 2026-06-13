import numpy as np
from biotite.structure import AtomArray

from rfd3.trainer import trainer_utils
from rfd3.trainer.trainer_utils import indices_to_components_, process_unindexed_outputs


def _make_atom_array_with_ambiguous_geometry() -> AtomArray:
    atom_array = AtomArray(6)
    atom_array.chain_id = np.array(["A", "A", "B", "B", "X0", "X0"])
    atom_array.res_id = np.array([1, 1, 2, 2, 1, 1], dtype=int)
    atom_array.ins_code = np.array(["", "", "", "", "", ""])
    atom_array.atom_name = np.array(["CA", "CB", "CA", "CB", "CA", "CB"])
    atom_array.res_name = np.array(["ALA", "ALA", "ALA", "ALA", "ALA", "ALA"])
    atom_array.coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
            [0.0, 0.0, 0.1],
            [10.0, 1.0, 0.1],
        ],
        dtype=float,
    )
    atom_array.set_annotation(
        "is_motif_atom_unindexed",
        np.array([False, False, False, False, True, True], dtype=bool),
    )
    atom_array.set_annotation("atomize", np.zeros(6, dtype=bool))
    atom_array.set_annotation(
        "src_component",
        np.array(["A1", "A1", "B2", "B2", "A1", "A1"], dtype=object),
    )
    atom_array.set_annotation("orig_res_id", np.array([1, 1, 2, 2, 1, 1], dtype=int))
    return atom_array


def test_process_unindexed_outputs_prefers_source_residue_mapping() -> None:
    atom_array = _make_atom_array_with_ambiguous_geometry()

    _, metadata = process_unindexed_outputs(atom_array)

    assert metadata["n_conjoined_residues"] == 0
    assert metadata["diffused_index_map"]["A1"] == "A1"


def test_indices_to_components_logs_src_component_and_example_id() -> None:
    atom_array = _make_atom_array_with_ambiguous_geometry()
    messages = []
    original_warning = trainer_utils.global_logger.warning

    try:
        trainer_utils.global_logger.warning = messages.append
        indices_to_components_(
            atom_array,
            np.array([0, 3]),
            token_pdb_id="A1",
            debug_context={"example_id": "demo-example", "prediction_index": 2},
        )
    finally:
        trainer_utils.global_logger.warning = original_warning

    assert len(messages) == 1
    assert "src_component=A1" in messages[0]
    assert "example_id=demo-example" in messages[0]
    assert "prediction_index=2" in messages[0]


def test_process_unindexed_outputs_skips_occupied_source_residue() -> None:
    atom_array = AtomArray(8)
    atom_array.chain_id = np.array(["A", "A", "B", "B", "X0", "X0", "X1", "X1"])
    atom_array.res_id = np.array([1, 1, 2, 2, 1, 1, 2, 2], dtype=int)
    atom_array.ins_code = np.array(["", "", "", "", "", "", "", ""])
    atom_array.atom_name = np.array(["CA", "CB", "CA", "CB", "CA", "CB", "CA", "CB"])
    atom_array.res_name = np.array(["ALA", "ALA", "ALA", "ALA", "ALA", "ALA", "ALA", "ALA"])
    atom_array.coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
            [0.0, 0.0, 0.1],
            [0.0, 1.0, 0.1],
            [0.0, 0.0, 0.2],
            [0.0, 1.0, 0.2],
        ],
        dtype=float,
    )
    atom_array.set_annotation(
        "is_motif_atom_unindexed",
        np.array([False, False, False, False, True, True, True, True], dtype=bool),
    )
    atom_array.set_annotation("atomize", np.zeros(8, dtype=bool))
    atom_array.set_annotation(
        "src_component",
        np.array(["A1", "A1", "B2", "B2", "A1", "A1", "A1", "A1"], dtype=object),
    )
    atom_array.set_annotation("orig_res_id", np.array([1, 1, 2, 2, 1, 1, 2, 2], dtype=int))
    messages = []
    original_warning = trainer_utils.global_logger.warning

    try:
        trainer_utils.global_logger.warning = messages.append
        _, metadata = process_unindexed_outputs(
            atom_array,
            debug_context={"example_id": "demo-example", "prediction_index": 0},
        )
    finally:
        trainer_utils.global_logger.warning = original_warning

    assert metadata["n_source_conflicts"] == 1
    assert any("occupied_by=['A1']" in message for message in messages)
