"""Resident warm daemon for the Stage 2 single-card launch path.

Same contract as ``tools/stage3_runtime/warm_daemon.py``: the resident process pays the torch
import once; a launch request forks a child that runs the trainer with
``runpy.run_path(..., run_name="__main__")`` under ``GENREC_SINGLE_GPU=1`` and the
request's env/cwd. The four-card DDP branch keeps using torchrun (fresh processes
cannot inherit the warm imports).
"""
from __future__ import annotations

import json
import os
import runpy
import socket
import sys
import traceback

SOCK_PATH = "/dev/shm/genrec-stage2-warm.sock"


def _run_child(request: dict) -> None:
    # Initialise before the outer try: a failure in the request setup (env/cwd/log)
    # must report its own traceback, not an UnboundLocalError from this finally.
    rc = 1
    try:
        os.environ.update({str(k): str(v) for k, v in request.get("env", {}).items()})
        cwd = request.get("cwd")
        if cwd:
            os.chdir(cwd)
        log = request.get("log")
        if log:
            handle = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            os.write(handle, (str(request.get("banner", "")) + "\n").encode("utf-8"))
            os.dup2(handle, 1)
            os.dup2(handle, 2)
            os.close(handle)
        rc = 0
        try:
            # runpy does not prepend the script directory to sys.path (unlike ``python script.py``)
            sys.path.insert(0, os.path.dirname(os.path.abspath(request["script"])))
            if request.get("call") == "main":
                import importlib.util

                spec = importlib.util.spec_from_file_location(
                    "genrec_stage2_warm_main", request["script"])
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                module.main()
            else:
                runpy.run_path(request["script"], run_name="__main__")
        except SystemExit as exc:
            rc = int(exc.code or 0)
        except BaseException:  # noqa: BLE001
            traceback.print_exc()
            rc = 1
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        rc = 1
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:  # noqa: BLE001
            pass
        os._exit(rc)


def _handle(conn: socket.socket) -> None:
    with conn:
        data = b""
        while not data.endswith(b"\n"):
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
        try:
            request = json.loads(data.decode())
        except Exception:  # noqa: BLE001
            try:
                conn.sendall(b'{"error": "bad request"}\n')
            except OSError:
                pass
            return
        pid = os.fork()
        if pid == 0:  # pragma: no cover - the child never returns
            conn.close()
            _run_child(request)
        _, status = os.waitpid(pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        try:
            conn.sendall(json.dumps({"rc": rc}).encode() + b"\n")
        except OSError:
            pass


def serve() -> None:
    import torch  # noqa: F401  the whole point: pay this once
    import transformers  # noqa: F401

    if os.path.exists(SOCK_PATH):
        os.unlink(SOCK_PATH)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(SOCK_PATH)
    server.listen(8)
    os.chmod(SOCK_PATH, 0o600)
    print("stage2 warm daemon ready pid=%d" % os.getpid(), flush=True)

    while True:
        conn, _ = server.accept()
        _handle(conn)


if __name__ == "__main__":
    serve()
