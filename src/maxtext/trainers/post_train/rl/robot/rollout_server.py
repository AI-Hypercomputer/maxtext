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

"""The rollout server: vLLM-TPU serving a MaxText model (through maxtext_vllm_adapter) to the robot agent loops.

Unlike the OpenAI chat endpoint it takes **token ids** plus the images those ids reference, so the agent loop controls
the context exactly (PEAR-style: the chat template is rendered once, then the context grows by generated tokens and
tokenized observations, which also keeps prefix caching effective). Runs in the sampler venv on its own chips:

  source ~/projects/rl_robotics/scripts/env_vllm.sh
  $PY -m maxtext.trainers.post_train.rl.robot.rollout_server --model_name qwen3-vl-2b \
      --hf_id Qwen/Qwen3-VL-2B-Thinking --load_parameters_path /dev/shm/checkpoints/qwen3-vl-2b-thinking/unscanned/0/items \
      --tp 2 --max_model_len 16384 --port 8300

Endpoints:
  GET  /health            -> {"ok": true, "weights_version": int, ...}
  POST /generate          -> {"token_ids", "logprobs", "finish_reason", "num_cached_tokens", "num_prompt_tokens"}
       body: {"request_id", "prompt_token_ids": [int], "images": [base64 png], "max_tokens", "temperature", "top_p",
              "top_k", "seed", "logprobs": bool, "stop_token_ids": [int]}
  POST /update_weights    -> reloads the model weights from a checkpoint path (phase 3); {"path": str}
"""

from __future__ import annotations

import argparse
import json
import asyncio
import base64
import io
import logging
import os
import time
import uuid
from typing import Any

logger = logging.getLogger("rollout_server")


def build_engine_args(args):
  """vLLM engine arguments, as maxtext.inference.vllm_decode builds them for the MaxText adapter."""
  from vllm.engine.arg_utils import AsyncEngineArgs  # pylint: disable=import-outside-toplevel

  additional_config = {
      "maxtext_config": {
          "model_name": args.model_name,
          "use_multimodal": True,
          "weight_dtype": "bfloat16",
          "allow_split_physical_axes": True,
          "scan_layers": args.scan_layers,
          "load_parameters_path": args.load_parameters_path,
      },
      "sharding": {"sharding_strategy": {"enable_dp_attention": False}},
  }
  kwargs = {
      "model": args.hf_id,
      "tokenizer": args.hf_id,
      "max_model_len": args.max_model_len,
      "tensor_parallel_size": args.tp,
      "hf_overrides": {"architectures": ["MaxTextForCausalLM"]},
      "gpu_memory_utilization": args.hbm,
      "max_num_batched_tokens": args.max_num_batched_tokens,
      "max_num_seqs": args.max_num_seqs,
      "enable_prefix_caching": True,
      "limit_mm_per_prompt": {"image": args.max_images},
      "additional_config": additional_config,
      "disable_log_stats": False,
  }
  if args.engine_kwargs:
    kwargs.update(json.loads(args.engine_kwargs))  # profiling knobs override the defaults above
  return AsyncEngineArgs(**kwargs)


def create_app(args):
  """Builds the FastAPI app around one AsyncLLM."""
  # pylint: disable=import-outside-toplevel
  import jax

  # The frontend only tokenizes and preprocesses images; the TPU belongs to the spawned engine core
  # (VLLM_WORKER_MULTIPROC_METHOD=spawn). jax.config is process-local, unlike JAX_PLATFORMS, which the child would inherit.
  jax.config.update("jax_platforms", "cpu")

  from fastapi import FastAPI, HTTPException
  from flax.core.spmd import logical_axis_rules
  from PIL import Image
  from vllm import SamplingParams
  from vllm.v1.engine.async_llm import AsyncLLM

  from maxtext.configs import pyconfig
  from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
  import maxtext.integration.vllm.maxtext_vllm_adapter as adapter  # noqa: F401  pylint: disable=unused-import

  os.environ["MAXTEXT_MODEL_NAME"] = args.model_name
  os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
  vllm_cfg = pyconfig.initialize(["", os.path.join(MAXTEXT_CONFIGS_DIR, "inference", "vllm.yml"), "log_config=False"])
  t0 = time.time()
  with logical_axis_rules(vllm_cfg.logical_axis_rules):
    engine = AsyncLLM.from_engine_args(build_engine_args(args))
  logger.info("engine up in %.1fs", time.time() - t0)

  app = FastAPI()
  state: dict[str, Any] = {"weights_version": 0, "requests": 0, "generated_tokens": 0, "started": time.time()}
  weights_lock = asyncio.Lock()

  async def watchdog():
    """A dead engine core (e.g. a libtpu fault) cannot be revived in place: exit, and the launcher restarts us."""
    while True:
      await asyncio.sleep(5.0)
      if getattr(engine, "errored", False):
        logger.error("engine core is dead: exiting for a restart")
        await asyncio.sleep(1.0)
        os._exit(3)  # pylint: disable=protected-access

  @app.on_event("startup")
  async def _start_watchdog():
    asyncio.create_task(watchdog())

  @app.get("/health")
  async def health():
    if getattr(engine, "errored", False):
      raise HTTPException(status_code=503, detail="engine core is dead")
    return {
        "ok": True,
        "model_name": args.model_name,
        "hf_id": args.hf_id,
        "load_parameters_path": args.load_parameters_path,
        **state,
    }

  @app.post("/reset_prefix_cache")
  async def reset_prefix_cache():
    await engine.reset_prefix_cache()
    return {"ok": True}

  @app.post("/shutdown")
  async def shutdown():
    """Exits (code 0) after replying; the launcher loop restarts the server on the checkpoint its pointer names
    (the robust weight hand-off: no in-place swap of device buffers)."""

    async def _exit():
      await asyncio.sleep(0.5)
      logger.info("shutdown requested: exiting for a restart")
      os._exit(0)  # pylint: disable=protected-access

    asyncio.create_task(_exit())
    return {"ok": True}

  @app.post("/generate")
  async def generate(body: dict):
    async with weights_lock:  # a weight update drains generation
      pass
    prompt_token_ids = body["prompt_token_ids"]
    images = [Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB") for b in body.get("images", [])]
    prompt: dict[str, Any] = {"prompt_token_ids": prompt_token_ids}
    if images:
      prompt["multi_modal_data"] = {"image": images}
    want_logprobs = bool(body.get("logprobs", True))
    sampling = SamplingParams(
        max_tokens=int(body.get("max_tokens", 1024)),
        temperature=float(body.get("temperature", 1.0)),
        top_p=float(body.get("top_p", 1.0)),
        top_k=int(body.get("top_k", -1)),
        seed=body.get("seed"),
        logprobs=1 if want_logprobs else None,
        stop_token_ids=body.get("stop_token_ids"),
        skip_special_tokens=False,
    )
    request_id = str(body.get("request_id") or uuid.uuid4().hex)
    final = None
    try:
      async for output in engine.generate(prompt, sampling, request_id):
        final = output
    except Exception as exc:  # pylint: disable=broad-exception-caught
      logger.exception("generate failed")
      raise HTTPException(status_code=500, detail=repr(exc)) from exc
    assert final is not None
    comp = final.outputs[0]
    logprobs = None
    if want_logprobs and comp.logprobs is not None:
      logprobs = [float(lp[t].logprob) if t in lp else None for lp, t in zip(comp.logprobs, comp.token_ids)]
    state["requests"] += 1
    state["generated_tokens"] += len(comp.token_ids)
    return {
        "token_ids": list(comp.token_ids),
        "logprobs": logprobs,
        "finish_reason": comp.finish_reason,
        "num_cached_tokens": final.num_cached_tokens,
        "num_prompt_tokens": len(final.prompt_token_ids),
        "weights_version": state["weights_version"],
    }

  @app.post("/update_weights")
  async def update_weights(body: dict):
    """Loads the trainer's flat params (``weights.save_flat_params``) from ``body["path"]`` into the running model."""
    from maxtext.trainers.post_train.rl.robot.weights import reload_into_runner

    path = body["path"]
    async with weights_lock:
      t0 = time.time()
      try:
        await engine.reset_prefix_cache()  # scheduler-side: must precede freeing the KV cache (tpu_worker docs)
        results = await engine.collective_rpc(reload_into_runner, args=(path,))
        await engine.reset_prefix_cache()
        if hasattr(engine, "reset_encoder_cache"):
          await engine.reset_encoder_cache()  # scheduler + worker together: vision embeddings of the old weights
      except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.exception("update_weights failed")
        raise HTTPException(status_code=500, detail=repr(exc)) from exc
      state["weights_version"] += 1
    logger.info("weights updated from %s in %.1fs: %s", path, time.time() - t0, results[0] if results else None)
    return {
        "ok": True,
        "weights_version": state["weights_version"],
        "seconds": round(time.time() - t0, 1),
        "result": results[0] if results else None,
    }

  return app


def main(argv=None):
  parser = argparse.ArgumentParser()
  parser.add_argument("--model_name", required=True)
  parser.add_argument("--hf_id", required=True)
  parser.add_argument("--load_parameters_path", required=True)
  parser.add_argument("--scan_layers", action="store_true")
  parser.add_argument("--tp", type=int, default=1)
  parser.add_argument("--max_model_len", type=int, default=16384)
  parser.add_argument("--max_num_batched_tokens", type=int, default=16384)
  parser.add_argument("--max_num_seqs", type=int, default=64)
  parser.add_argument("--engine_kwargs", default="", help="JSON of extra AsyncEngineArgs fields (profiling knobs)")
  parser.add_argument("--max_images", type=int, default=64)
  parser.add_argument("--hbm", type=float, default=0.6)
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8300)
  args = parser.parse_args(argv)
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

  import uvicorn  # pylint: disable=import-outside-toplevel

  app = create_app(args)
  uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
  main()
