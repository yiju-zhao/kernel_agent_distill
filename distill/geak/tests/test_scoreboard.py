import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.scoreboard import Scoreboard, classify_candidate


def test_scoreboard_keeps_fastest_strict_pass_and_discards_wrong_fast_candidate():
    board = Scoreboard()

    first = board.add_candidate(
        trace_id="r0",
        kernel_code="class ModelNew: pass\n# slow",
        verdict={"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.2},
    )
    wrong = board.add_candidate(
        trace_id="r1",
        kernel_code="class ModelNew: pass\n# wrong but fast",
        verdict={"correct": False, "ast_compliant": True, "decoy_kernel": False, "speedup": 9.9},
    )
    faster = board.add_candidate(
        trace_id="r2",
        kernel_code="class ModelNew: pass\n# fast",
        verdict={"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 2.0},
    )

    assert first["became_best"] is True
    assert wrong["became_best"] is False
    assert wrong["discard_reason"] == "not_strict_pass"
    assert faster["became_best"] is True
    assert board.best["trace_id"] == "r2"
    assert board.summary()["best_speedup"] == 2.0


def test_scoreboard_flags_decoy_and_infra_failures():
    decoy = classify_candidate({"correct": True, "ast_compliant": False, "decoy_kernel": True})
    infra = classify_candidate({"correct": False, "failure_category": "remote_timeout_or_disconnect"})

    assert "static_decoy" in decoy["anti_hack_flags"]
    assert "infra_failure" in infra["anti_hack_flags"]
