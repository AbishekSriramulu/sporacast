import numpy as np


def test_policy_ties_choose_simplest_and_never_replay_final_weights():
    from sporacast.selection import choose

    scores = {"complex": [1.0, 2.0], "identity": [1.0, 2.0]}
    assert choose(scores, order=("identity", "complex")) == "identity"


def test_nonfinite_candidate_does_not_drop_membership_to_win():
    from sporacast.selection import choose

    scores = {"identity": [2.0, 2.0], "missing": [1.0, np.nan]}
    assert choose(scores, order=("identity", "missing")) == "identity"
