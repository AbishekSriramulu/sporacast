import numpy as np
import pytest


def test_explicit_state_roundtrip_and_no_object_arrays(tmp_path):
    from sporacast.persistence import read_state, write_state

    value = {"ids": ("a", "b"), "matrix": np.array([[1.0, np.nan], [0.0, 4.0]]), "n": np.int64(3)}
    write_state(tmp_path, value)
    loaded = read_state(tmp_path)
    assert loaded["ids"] == ("a", "b")
    np.testing.assert_equal(loaded["matrix"], value["matrix"])
    assert loaded["n"] == 3
    with pytest.raises(ValueError, match="object"):
        write_state(tmp_path / "bad", {"x": np.array([object()], dtype=object)})
