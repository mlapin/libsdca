"""Processes that need the same first-use build at once compile it once.

Each compile of a framework extension takes gigabytes of memory; four processes compiling
both extensions at once starved a 16 GB CI runner. The others wait on the build's lock file
and load the library the first one built. A stand-in compiler logs each call and sleeps, so
that the processes overlap.

A build takes minutes with GCC on x86-64 (4.6 minutes and 4.4 GB on an EPYC 7J13): the
compiling process says so, and a process that waits for another's build says that it waits.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from child_process import pythonpath

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="no fcntl lock on Windows")

COMPILER = """#!/bin/sh
case "$1" in --version) echo "stand-in 1.0"; exit 0 ;; esac
echo compile >> "{log}"
sleep 2
while [ "$#" -gt 0 ]; do
  if [ "$1" = "-o" ]; then : > "$2"; fi
  shift
done
"""

BUILD = """
from libsdca import _extensions as e
build = e.Build(
    env="SDCA_TEST_BUILD", source="_jax_cpu.cpp", what="the test build",
    cflags=list, link=list, key=lambda: ["lock-test"], missing=lambda: None,
)
"""
CHILD = BUILD + "library, reason = e.load(build, str)\nprint(library, reason)\n"


def _environment(tmp_path: Path) -> dict[str, str]:
    log = tmp_path / "compiles.log"
    compiler = tmp_path / "cxx"
    compiler.write_text(COMPILER.format(log=log))
    compiler.chmod(0o755)
    env = dict(os.environ, CXX=str(compiler), SDCA_CACHE_DIR=str(tmp_path / "cache"))
    env.pop("SDCA_TEST_BUILD", None)
    env["PYTHONPATH"] = pythonpath(env)
    return env


def _child(tmp_path: Path, env: dict[str, str], code: str = CHILD) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_concurrent_processes_compile_a_build_once(tmp_path: Path) -> None:
    env = _environment(tmp_path)
    children = [_child(tmp_path, env) for _ in range(4)]
    outputs = [child.communicate(timeout=120) for child in children]
    for child, (out, err) in zip(children, outputs, strict=True):
        assert child.returncode == 0, err
        library, *reason = out.split()
        assert not reason, out
        assert Path(library).is_file()
    assert (tmp_path / "compiles.log").read_text().splitlines() == ["compile"]
    messages = "".join(err for _, err in outputs)
    assert messages.count("libsdca: building the test build once") == 1, messages
    assert "can take several minutes" in messages


def test_a_process_says_when_it_waits_for_another_processs_build(tmp_path: Path) -> None:
    import fcntl
    import threading

    env = _environment(tmp_path)
    where = subprocess.run(
        [sys.executable, "-c", BUILD + "print(e.library(build).parent)"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    directory = Path(where.stdout.strip())
    directory.parent.mkdir(parents=True)
    with open(directory.with_name(directory.name + ".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # another process's build in progress
        child = _child(tmp_path, env)
        assert child.stderr is not None
        watchdog = threading.Timer(60, child.kill)  # a silent child would block for good
        watchdog.start()
        line = child.stderr.readline()  # blocks until the child reports
        watchdog.cancel()
        assert "libsdca: waiting for another process to build the test build" in line, line
        assert child.poll() is None  # still waiting for the lock
        fcntl.flock(lock, fcntl.LOCK_UN)
    out, err = child.communicate(timeout=120)
    assert child.returncode == 0, err
    library, *reason = out.split()
    assert not reason, out
    assert Path(library).is_file()
