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

"""The simulator worker loop: runs in the simulator's own interpreter (e.g. the LIBERO venv), serves stateless
rollout requests over a ``multiprocessing.connection`` pipe.

  python -m maxtext.rl_envs.sim.worker --env_class maxtext.rl_envs.libero.env.LiberoEnv --address <socket> --authkey <hex>

Envs are built lazily per distinct env args and kept for the process's life (the LIBERO benchmark objects and MuJoCo
models are expensive to build); a call replays the history from the initial state, so the process holds no episode.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import traceback
from multiprocessing.connection import Client


def _resolve(dotted: str):
  module_name, _, attr = dotted.rpartition(".")
  return getattr(importlib.import_module(module_name), attr)


def serve(env_class_path: str, address: str, authkey: bytes) -> None:
  """Runs the simulator worker RPC loop over AF_UNIX."""
  env_class = _resolve(env_class_path)
  env_class.process_setup()  # the family's process-wide setup (GL backend, thread counts), before heavy imports
  conn = Client(address, family="AF_UNIX", authkey=authkey)
  conn.send({"ready": True, "pid": os.getpid()})
  env_by_args: dict[str, object] = {}
  while True:
    try:
      request = conn.recv()
    except EOFError:
      break
    if request is None:  # the pool's shutdown
      break
    try:
      key = json.dumps(request["env_args"], sort_keys=True)
      env = env_by_args.get(key)
      if env is None:
        env = env_by_args[key] = env_class(**request["env_args"])
      reply = env.rollout(request.get("history", []), request.get("action"))
    except Exception:  # pylint: disable=broad-exception-caught
      reply = {"error": traceback.format_exc()}
    conn.send(reply)
  conn.close()


def main(argv=None) -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--env_class", required=True)
  parser.add_argument("--address", required=True)
  parser.add_argument("--authkey", required=True, help="hex")
  args = parser.parse_args(argv)
  try:
    serve(args.env_class, args.address, bytes.fromhex(args.authkey))
  except KeyboardInterrupt:
    pass
  sys.exit(0)


if __name__ == "__main__":
  main()
