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

"""HTTP client of the rollout server (trainer side)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx

from maxtext.trainers.post_train.rl.robot.conversation import png_to_b64


@dataclass
class Generation:
  token_ids: list[int]
  logprobs: list[float | None] | None
  finish_reason: str
  num_cached_tokens: int | None
  num_prompt_tokens: int
  weights_version: int


class RolloutClient:
  """Talks to ``rollout_server`` over HTTP; one client is shared by every agent loop of a process."""

  def __init__(self, base_url: str, timeout_s: float = 3600.0, max_connections: int = 256, max_retries: int = 3) -> None:
    self.base_url = base_url.rstrip("/")
    self.max_retries = max_retries
    self._client = httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_s, connect=30.0),
        limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections),
    )

  async def close(self) -> None:
    await self._client.aclose()

  async def health(self) -> dict[str, Any]:
    r = await self._client.get(f"{self.base_url}/health")
    r.raise_for_status()
    return r.json()

  async def wait_ready(self, timeout_s: float = 1800.0) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while True:
      try:
        return await self.health()
      except (httpx.HTTPError, OSError):
        if loop.time() > deadline:
          raise
        await asyncio.sleep(5.0)

  async def generate(
      self,
      prompt_token_ids: list[int],
      images: list[bytes],
      *,
      max_tokens: int,
      temperature: float = 1.0,
      top_p: float = 1.0,
      top_k: int = -1,
      seed: int | None = None,
      logprobs: bool = True,
      request_id: str | None = None,
  ) -> Generation:
    """Requests one policy generation turn from the rollout server with retries."""
    body = {
        "request_id": request_id,
        "prompt_token_ids": prompt_token_ids,
        "images": [png_to_b64(p) for p in images],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "logprobs": logprobs,
    }
    d = None
    for attempt in range(self.max_retries + 1):
      try:
        r = await self._client.post(f"{self.base_url}/generate", json=body)
        r.raise_for_status()
        d = r.json()
        break
      except (httpx.HTTPError, OSError):
        if attempt >= self.max_retries:
          raise
        await asyncio.sleep(min(60.0, 5.0 * (attempt + 1)))
        await self.wait_ready(timeout_s=1800.0)  # the server may be restarting
    assert d is not None
    return Generation(
        token_ids=d["token_ids"],
        logprobs=d.get("logprobs"),
        finish_reason=d["finish_reason"],
        num_cached_tokens=d.get("num_cached_tokens"),
        num_prompt_tokens=d["num_prompt_tokens"],
        weights_version=d.get("weights_version", 0),
    )

  async def shutdown(self) -> None:
    try:
      await self._client.post(f"{self.base_url}/shutdown", timeout=30.0)
    except (httpx.HTTPError, OSError):
      pass

  async def update_weights(self, path: str) -> dict[str, Any]:
    """Asks the rollout server to load new flat weights in place."""
    for attempt in range(self.max_retries + 1):
      try:
        r = await self._client.post(f"{self.base_url}/update_weights", json={"path": path}, timeout=3600.0)
        r.raise_for_status()
        return r.json()
      except (httpx.HTTPError, OSError):
        if attempt >= self.max_retries:
          raise
        await asyncio.sleep(10.0)
        await self.wait_ready(timeout_s=1800.0)
    raise RuntimeError("unreachable")
