# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A pool of simulator worker processes (trainer side).

Each worker is the simulator venv's interpreter running ``maxtext.rl_envs.sim.worker`` and connecting back over a
unix socket. Requests are stateless (env args + native-action history + one action), so any idle worker serves any
episode. ``rollout`` is a coroutine: the trainer's asyncio agent loops await it while other trajectories generate.
A worker that errors or times out is killed and restarted; its caller gets ``SimulatorError``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, Listener
from typing import Any

from maxtext.rl_envs.sim.schemas import EnvResult, Request

logger = logging.getLogger(__name__)


class SimulatorError(RuntimeError):
  """The simulator could not carry out a request (a worker crashed, timed out, or raised)."""


@dataclass
class _Worker:
  index: int
  process: subprocess.Popen | None = None
  conn: Connection | None = None
  log_path: str = ""
  calls: int = 0
  started_at: float = field(default_factory=time.monotonic)


class SimulatorPool:
  """``n`` simulator workers of one env family."""

  def __init__(
      self,
      env_class_path: str,
      python: str,
      n: int,
      log_dir: str,
      env: dict[str, str] | None = None,
      pythonpath: str | None = None,
      start_timeout_s: float = 600.0,
      call_timeout_s: float = 180.0,
  ) -> None:
    self.env_class_path = env_class_path
    self.python = python
    self.n = n
    self.log_dir = log_dir
    self.extra_env = dict(env or {})
    self.pythonpath = pythonpath
    self.start_timeout_s = start_timeout_s
    self.call_timeout_s = call_timeout_s
    os.makedirs(log_dir, exist_ok=True)
    self._socket_dir = tempfile.mkdtemp(prefix="maxtext_sim_")
    self._address = os.path.join(self._socket_dir, "sock")
    self._authkey = secrets.token_bytes(16)
    self._listener = Listener(self._address, family="AF_UNIX", authkey=self._authkey)
    self._workers: list[_Worker] = []
    self._idle: asyncio.Queue[_Worker] | None = None
    self._executor = ThreadPoolExecutor(max_workers=max(4, n), thread_name_prefix="sim-io")
    self._lock = threading.Lock()
    self.stats = {"calls": 0, "errors": 0, "timeouts": 0, "restarts": 0, "seconds": 0.0}

  # ---- lifecycle -------------------------------------------------------------------------------------------------

  def start(self) -> None:
    """Starts every worker and waits for their ready messages (blocking)."""
    for i in range(self.n):
      self._workers.append(self._spawn(i))
    deadline = time.monotonic() + self.start_timeout_s
    for worker in self._workers:
      self._accept(worker, deadline)
    logger.info("SimulatorPool: %d workers of %s ready", self.n, self.env_class_path)

  async def astart(self) -> None:
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(self._executor, self.start)
    self._idle = asyncio.Queue()
    for worker in self._workers:
      self._idle.put_nowait(worker)

  def close(self) -> None:
    for worker in self._workers:
      self._kill(worker)
    self._listener.close()
    self._executor.shutdown(wait=False)

  # ---- requests --------------------------------------------------------------------------------------------------

  async def rollout(self, env_args: dict[str, Any], history: list[Any], action: Any | None) -> EnvResult:
    """Replays ``history`` from the episode's initial state and runs ``action`` (None: the initial observation)."""
    assert self._idle is not None, "call astart() first"
    worker = await self._idle.get()
    loop = asyncio.get_running_loop()
    request: Request = {"env_args": env_args, "history": history, "action": action}
    t0 = time.monotonic()
    try:
      reply = await loop.run_in_executor(self._executor, self._call, worker, request)
    finally:
      self.stats["seconds"] += time.monotonic() - t0
      self.stats["calls"] += 1
      self._idle.put_nowait(worker)
    if "error" in reply:
      self.stats["errors"] += 1
      raise SimulatorError(f"worker {worker.index} failed on {json.dumps(env_args)}:\n{reply['error']}")
    return reply  # type: ignore[return-value]

  # ---- internals -------------------------------------------------------------------------------------------------

  def _call(self, worker: _Worker, request: Request) -> dict[str, Any]:
    """Sends one RPC request to a simulator worker, restarting it on failure."""
    conn = worker.conn
    if conn is None or worker.process is None or worker.process.poll() is not None:
      self._restart(worker)
      conn = worker.conn
    try:
      conn.send(request)
      if not conn.poll(self.call_timeout_s):
        self.stats["timeouts"] += 1
        self._restart(worker)
        return {"error": f"timeout after {self.call_timeout_s:.0f}s (worker restarted)"}
      reply = conn.recv()
      worker.calls += 1
      return reply
    except (EOFError, OSError, BrokenPipeError) as exc:
      self._restart(worker)
      return {"error": f"worker connection lost: {exc!r} (worker restarted)"}

  def _spawn(self, index: int) -> _Worker:
    """Spawns one simulator worker subprocess."""
    worker = _Worker(index=index)
    worker.log_path = os.path.join(self.log_dir, f"sim_worker_{index}.log")
    env = dict(os.environ)
    env.update(self.extra_env)
    if self.pythonpath:
      env["PYTHONPATH"] = self.pythonpath + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [
        self.python,
        "-m",
        "maxtext.rl_envs.sim.worker",
        "--env_class",
        self.env_class_path,
        "--address",
        self._address,
        "--authkey",
        self._authkey.hex(),
    ]
    with open(worker.log_path, "ab") as log:
      worker.process = subprocess.Popen(  # pylint: disable=consider-using-with
          cmd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
      )
    return worker

  def _accept(self, worker: _Worker, deadline: float) -> None:
    """Accepts the worker socket connection and validates its ready handshake."""
    # the listener accepts in start order; each accept is matched to the next worker without a connection
    remaining = deadline - time.monotonic()
    if remaining <= 0:
      raise TimeoutError(f"simulator worker {worker.index} did not start in {self.start_timeout_s:.0f}s")
    conn = self._listener.accept()
    if not conn.poll(remaining):
      raise TimeoutError(f"simulator worker did not send ready in {self.start_timeout_s:.0f}s")
    ready = conn.recv()
    if not (isinstance(ready, dict) and ready.get("ready")):
      raise RuntimeError(f"unexpected simulator handshake: {ready!r}")
    worker.conn = conn

  def _kill(self, worker: _Worker) -> None:
    """Closes the worker connection and terminates its subprocess."""
    if worker.conn is not None:
      try:
        worker.conn.close()
      except OSError:
        pass
      worker.conn = None
    if worker.process is not None and worker.process.poll() is None:
      worker.process.kill()
      try:
        worker.process.wait(timeout=10)
      except subprocess.TimeoutExpired:
        pass
    worker.process = None

  def _restart(self, worker: _Worker) -> None:
    with self._lock:
      self.stats["restarts"] += 1
      logger.warning("SimulatorPool: restarting worker %d (log: %s)", worker.index, worker.log_path)
      self._kill(worker)
      fresh = self._spawn(worker.index)
      worker.process, worker.log_path, worker.started_at = fresh.process, fresh.log_path, time.monotonic()
      self._accept(worker, time.monotonic() + self.start_timeout_s)
