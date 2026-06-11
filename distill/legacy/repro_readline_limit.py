"""Minimal repro for the serve_opus readline-limit bug.

Spawns a subprocess that prints ONE line longer than asyncio's default 64 KiB
StreamReader buffer, then reads it via readline() exactly like claude-code-server.py.

- default limit (2**16)  -> readline() raises ValueError (the bug)
- raised  limit (64 MiB) -> readline() returns the whole line (the fix)
"""
import asyncio

LINE_BYTES = 200_000          # one ~200 KB line, like a big stream-json message
RAISED_LIMIT = 64 * 1024 * 1024


async def try_read(limit):
    cmd = ["python3", "-c", f"print('x' * {LINE_BYTES})"]
    kw = {} if limit is None else {"limit": limit}
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, **kw
    )
    try:
        line = await proc.stdout.readline()
        return ("ok", len(line))
    except ValueError as e:
        return ("ValueError", str(e))
    finally:
        if proc.returncode is None:
            proc.terminate()
            await proc.wait()


async def main():
    default = await try_read(None)
    raised = await try_read(RAISED_LIMIT)
    print(f"default 64KiB limit -> {default}")
    print(f"raised  64MiB limit -> {raised}")
    assert default[0] == "ValueError", "expected the bug to reproduce on default limit"
    assert raised[0] == "ok" and raised[1] >= LINE_BYTES, "raised limit should read the full line"
    print("REPRO OK: default limit crashes, raised limit reads the full line.")


asyncio.run(main())
