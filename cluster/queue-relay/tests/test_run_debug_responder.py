import os, subprocess

WRAP = os.path.join(os.path.dirname(__file__), "..", "run_debug_responder.sh")


def test_wrapper_exists_and_executable():
    assert os.path.isfile(WRAP)
    assert os.access(WRAP, os.X_OK)


def test_wrapper_parses_and_wires_responder():
    # bash -n: syntax check without executing
    subprocess.run(["bash", "-n", WRAP], check=True)
    text = open(WRAP).read()
    assert "relay_debug_responder.py" in text
    assert "flock -n" in text
    assert "DEBUG_RESPONDER_TTL" in text
    assert ".relay.env" in text
