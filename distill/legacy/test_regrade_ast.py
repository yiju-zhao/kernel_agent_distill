import os, sys, subprocess, json
HERE = os.path.dirname(os.path.abspath(__file__))

def test_regrade_counts_reconcile():
    out = subprocess.run([sys.executable, os.path.join(HERE,"regrade_ast.py")],
                         capture_output=True, text=True, env=dict(os.environ, CLONE=os.environ["CLONE"]))
    assert out.returncode==0, out.stderr
    data = json.loads(out.stdout.splitlines()[-1])
    assert data["total"] == 100
    assert 10 <= data["compliant"] <= 35      # new-std AST gate yields 16; manual audit (~26) was based on tl.dot count, not strict forward() purity
