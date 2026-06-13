import numpy as np
from biotite.structure import AtomArray

from rfd3.metrics.hbonds_hbplus_metrics import simplified_processing_atom_array


def _make_virtual_only_atom_array() -> AtomArray:
    atom_array = AtomArray(2)
    atom_array.chain_id = np.array(["A", "A"])
    atom_array.res_id = np.array([1, 1], dtype=int)
    atom_array.ins_code = np.array(["", ""])
    atom_array.atom_name = np.array(["V1", "V2"])
    atom_array.res_name = np.array(["UNK", "UNK"])
    atom_array.coord = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    return atom_array


def test_simplified_processing_handles_missing_central_atom() -> None:
    processed = simplified_processing_atom_array([_make_virtual_only_atom_array()])

    assert len(processed) == 1
    assert processed[0].array_length() == 2
    np.testing.assert_array_equal(processed[0].res_name, np.array(["UNK", "UNK"]))
