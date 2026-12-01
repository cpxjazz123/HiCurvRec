"""Persistent Stage3 warm process: import torch/transformers once, fork per launch.

The Stage3 harness pays a ~2-4 minute cold import of torch + transformers on this host
(network filesystem). A forked child inherits those imports for free, so this daemon keeps
them resident and handles one launch request per connection on a Unix socket.

Protocol (one JSON line in, one JSON line out):
  in : {"script": <harness path>, "env": {str: str}, "log": <log path>, "banner": <str>}
  out: {"rc": <int>}

Each request runs in its own thread, so a long training child never blocks the next launch.
The daemon never initializes CUDA (only ``import torch``), so the fork happens before any
CUDA context exists -- the standard fork-safe point.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import traceback

SOCK_TEMPLATE = "/dev/shm/genrec-stage3-warm-{mode}.sock"
MODES = ("ddp4", "single-gpu")


def _run_child(request: dict) -> None:
    try:
        os.environ.update({str(k): str(v) for k, v in request.get("env", {}).items()})
        log = request.get("log")
        if log:
            handle = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            os.write(handle, (str(request.get("banner", "")) + "\n").encode("utf-8"))
            os.dup2(handle, 1)
            os.dup2(handle, 2)
            os.close(handle)
        command = request.get("cmd")
        if command:
            import subprocess
            rc = subprocess.call([str(part) for part in command], env=os.environ,
                                 cwd=request.get("cwd") or None)
            os._exit(int(rc))
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "genrec_stage3_warm_child", request["script"])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rc = 0
        try:
            module._stage3_worker()  # type: ignore[attr-defined]
        except SystemExit as exc:
            rc = int(exc.code or 0)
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


def _mode_env(mode: str) -> None:
    if mode == "single-gpu":
        os.environ["GENREC_SINGLE_GPU"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    elif mode == "ddp4":
        os.environ["GENREC_SINGLE_GPU"] = "0"
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    else:
        raise SystemExit("unknown Stage3 warm-daemon mode: " + str(mode))


def serve(mode: str = "ddp4") -> None:
    if mode not in MODES:
        raise SystemExit("unknown Stage3 warm-daemon mode: " + str(mode))
    _mode_env(mode)
    sock_path = SOCK_TEMPLATE.format(mode=mode)
    import torch  # noqa: F401  the whole point: pay this once
    import transformers  # noqa: F401

    if os.path.exists(sock_path):
        os.unlink(sock_path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(sock_path)
    server.listen(8)
    os.chmod(sock_path, 0o600)
    print("stage3 warm daemon ready mode=%s pid=%d" % (mode, os.getpid()), flush=True)

    while True:
        conn, _ = server.accept()
        # Handle synchronously: forking from a non-main thread can inherit a locked
        # mutex and wedge the child forever. Stage3 is a serial singleton, so one
        # in-flight request at a time is the supported contract.
        _handle(conn)


if __name__ == "__main__":
    serve(sys.argv[1] if len(sys.argv) > 1 else "ddp4")
