import os, sys, subprocess
_HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(_HERE)
PY = "/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10"


def test_driver_produces_all_artifacts():
    subprocess.run([PY, "run_report.py"], cwd=REPORT, check=True)
    for fn in ["findings.json", "report.html", "slide_outline.md"]:
        assert os.path.getsize(os.path.join(REPORT, fn)) > 0
    figs = os.listdir(os.path.join(REPORT, "figures"))
    assert sum(1 for x in figs if x.endswith(".png")) >= 6
