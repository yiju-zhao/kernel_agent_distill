import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.run_native_skill_pilot import _load_problems
from geak.run_native_skill_goal_pilot import add_args


def test_goal_pilot_defaults_to_bundled_conv_source():
    args = add_args(__import__("argparse").ArgumentParser()).parse_args([])

    assert args.external_source_root.endswith(
        "distill/geak/external_sources/ascendopgenagent_triton/9b4ebd8/skills/triton"
    )
    assert args.source_commit == "9b4ebd8"
    assert "add-triton-ascend-conv-skill/skills/triton/triton-ascend-conv" in args.source_url


def test_load_problems_respects_zero_limit(tmp_path):
    problems = tmp_path / "problems.jsonl"
    problems.write_text(json.dumps({"name": "p1"}) + "\n", encoding="utf-8")

    assert _load_problems(problems, 0) == []
