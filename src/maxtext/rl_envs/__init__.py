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

"""Robot-use RL environments for MaxText post-training.

The design follows PEAR (mit-han-lab/pear, Apache-2.0): a chat VLM reads a proprioceptive state and camera frames every
turn and answers with one fenced ```json block holding a delta action; a simulator family carries the action out and the
result becomes the next user turn; the reward is the episode's success. Nothing here imports JAX: the simulator workers
run in a separate interpreter (the simulator's own venv), and the trainer side talks to them over pipes.

Layout:
  protocol.py   the conversation protocol shared by every family (system prompt, turn text, json-block actions)
  episode.py    Episode (one trajectory's record) and the end reasons
  episodes.py   episode files -> env args (the "dataset": a product of env constructor arguments)
  sim/          SimulatorPool (trainer side) and the worker loop (simulator side), stateless replay semantics
  libero/       the LIBERO family: LiberoEnv (MuJoCo / robosuite) and its MotionController
  family.py     EnvFamily: what the agent loop needs of a family (prompts, schema, cameras, open/step)
  checker.py    CLI smoke test: one episode's first observation and one action
"""
