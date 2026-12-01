# Qwen3-VL-Thinking robotic RL (PEAR recipe) on MaxText — handover

Live doc for the MaxText-native GRPO + LIBERO demo. Scoping: `~/projects/rl_robotics/pear_to_maxtext_summary.md`, checklist: `~/projects/rl_robotics/TODO.md`.
All code edits are local on branch `hengtaoguo-rl` (no PRs). Scratch scripts/logs: `~/projects/rl_robotics/{scripts,logs}`.

## 1. Model facts (verified 2026-11-23)
- `Qwen/Qwen3-VL-2B-Thinking` and `Qwen/Qwen3-VL-4B-Thinking` have **config.json identical** to the `-Instruct` variants → reuse MaxText `qwen3-vl-2b` / `qwen3-vl-4b` (decoder `qwen3`, vision `qwen3_vl`, M-RoPE `[24,20,20]`, deepstack `[5,11,17]`, tied embeddings, eps 1e-6, rope θ 5e6). No onboarding needed; convert with `--hf_model_path`.
- 2B: 28 layers, H 2048, I 6144, 16q/8kv, head 128, 4.3 GB. 4B: 36 layers, H 2560, I 9728, 32q/8kv, 8.9 GB. Same ViT (24 × 1024, patch 16, merge 2 → 32 px/token).
- Thinking chat template: generation prompt ends with `<|im_start|>assistant\n<think>\n`; prior assistant `<think>…</think>` blocks are **stripped on re-render**. RL loop must extend context at the token level after the first render (PEAR style).
- Special ids: `<think>` 151667, `</think>` 151668, `<|vision_start|>` 151652, `<|image_pad|>` 151655, `<|vision_end|>` 151653, `<|im_end|>` 151645.

## 2. Phase status
| Phase | Status | Notes |
| --- | --- | --- |
| 0a HF → MaxText ckpt (2B-Thinking) | DONE | `scripts/00_convert_qwen3_vl_thinking.sh 2b` → `/dev/shm/checkpoints/qwen3-vl-2b-thinking/unscanned/0/items` (5.4 min, 3.2 GB, unscanned) |
| 0b logits check vs HF (image) | DONE | max KL **8.4e-4** (threshold 0.03), `scripts/02_logits_check.sh 2b` |
| 0c vLLM-TPU multi-image multi-turn smoke | DONE | `scripts/01_vllm_mm_smoke.py`, 3 turns × 2 images, logprobs, prefix cache hits across turns (see §5) |
| 0d chip split trainer/vLLM | DONE | `TPU_VISIBLE_CHIPS=0,1` / `2,3` with `TPU_CHIPS_PER_PROCESS_BOUNDS=1,2,1`, `TPU_PROCESS_BOUNDS=1,1,1`; holder on 0-1 + vLLM TP=2 on 2-3 ran concurrently |
| 1 LIBERO sim on VM | DONE | `scripts/10_make_venv_libero.sh` → `/dev/shm/venvs/venv_libero` (py3.10, mujoco 3.2.3, robosuite 1.4.0, LIBERO @ 8f1084e, system Mesa llvmpipe); `src/maxtext/rl_envs/` (protocol, episode(s), sim pool/worker, LIBERO env + MotionController, checker); `scripts/11_libero_check.sh`: 4 workers × 4 episodes × 3 actions OK, frames verified, ~7.6 s/call/worker cold (1.9 s amortized w/ 4 workers) |
| 2 agent loop / rollouts | DONE (baseline measured) | `src/maxtext/trainers/post_train/rl/robot/{rollout_server,rollout_client,conversation,agent_loop,collect_rollouts}.py`; `scripts/21_rollout_server.sh` (vLLM, chips 2-3) + `scripts/22_collect.sh`; token parity trainer↔sampler asserted every turn; prefix cache ≈95% across turns; zero-shot 2B-Thinking baseline below |
| 3 MaxText GRPO | DONE (loop closed) | `.../robot/{train_grpo_robot,trajectory_batch,weights}.py`, `configs/post_train/rl_robot.yml`; `smoke2`: 3 steps × 16 trajectories end to end (rollouts → update → checkpoint → sampler restart on it → next step), ~6.5 min/step; **local delta #2**: `layers/encoders.py` accepts `(B, N, C, T, H, W)` |
| 3b reward shaping / bootstrap | DONE (v1) | `rl_envs/libero/progress.py`: dense goal progress from BDDL predicates (reach + articulation / placement); `DELTA_LIMITS` clipping (±10 cm, ±0.5 rad); prompt rewritten (deltas, workspace facts); probe2: 8/8 groups with reward variance |
| 4 demo run | IN PROGRESS | `demo1` (04:06Z, think cap 1024, 8 turns): 24 min/step → stopped after step 1. `demo2` (04:34Z–06:47Z, 12 steps, ~8.5-12 min/step): reward flat (0.057) while the policy **collapsed to no-op actions** (mean \|Δx\| 38 → 0.2 cm by step 12; 383/384 actions 'reached' instantly) — standing still was above group-average under progress-only shaping. `demo3` (06:57Z–~14:30Z, task 0 "open the middle drawer", 40 steps, 11 min/step): + privileged `target` part + stall penalty 0.1 (base-policy probe with the target: mean max-progress 0.098 vs 0.013); reward 0.11 → 0.17 (step 9) → 0.10 (step 40), max-progress plateau **0.35**, 0 successes; the policy did converge on "forward + down toward the handle" (99% Δx>0, 97% Δz<0) but the task is **physically infeasible** for a down-pointing gripper (hand collides with the drawer above the handle). `demo4` = task 6 "put the cream cheese in the bowl" (see task study) |
| 4a task study (2026-11-24) | DONE | Scene geometry measured in sim (`scripts/27_scene_geometry.py`), scripted oracle with contact dump (`scripts/28_contact_probe.py`, in-process, venv_libero): **task 0** drawer: hand/drawer collision; **task 8** bowl→plate: bowl Ø10.7 cm > 8 cm gripper → rim grasp, and at the only rim point where the fingers close across the rim the 20-cm-wide hand hits the cabinet / wine rack → parked; **task 6** cream cheese (8.1×4.3×1.8 cm box) → bowl: oracle **succeeds in 8 turns** after two fixes in `progress.py`: grasp width measured along the actual finger axis from the collision boxes (`_body_extent_along`; robosuite `horizontal_radius` and geom `rbound` are both wrong for this), grasp height = object top − 1.2 cm clamped to [0.5, 3] cm above the body center (was a fixed +3 cm, i.e. above a flat box). Task 7 "turn on the stove" (no grasp) is the other easy candidate (needs a `turnon` knob-angle branch). |
| 4b demo4 / demo5 (task 6) | IN PROGRESS | `demo4` (19:44Z–22:27Z, 10 steps, ~15 min/step, 64 traj): reward 0.076 → 0.10 → **0.037**, never closed the gripper (max-progress stuck at 0.50 = "at the box"): from there the next reward needed close+lift at once → noise fitting. Fixes: (1) **grasp stage** in placement shaping (0.4 reach + 0.2 grasp + 0.4 place; grasp credits closing at the grasp point, 1.0 when held/carried, 0.3 for closing on nothing), (2) **`target.grip` hint** (−1 close / +1 open / 0) and target moves above the destination once held, prompt updated; oracle follows the hint and succeeds in 7 turns with monotone progress. `demo5` (96 traj/step = 8 trials × G12, CONC 96 > 64 sampler seqs, 48 sim workers, 8 turns, think cap 256) was restarted twice for bugs 24–25 (below); third launch 23:57Z. In the aborted attempts 1–2 trajectories per step already grasped the box (progress 0.60–0.62). |
| 4c demo5 result → demo6 | DONE | `demo5` (3rd launch 23:57Z–02:18Z, 6 steps, 22 min/step, full-length episodes, parse 100%): **first success at step 3** (trial 3, 8 turns, 65 sim steps; `videos/t6_demo5_step03/`), but reward 0.111 → 0.058 and grasps 5 → 0 by step 6 — the same decline as demo3/demo4 under three reward designs ⇒ the update, not the shaping. Symptoms: `opt/mean_logp` rising every step (entropy collapse), ~80% of trained tokens are thinking tokens, `mean_abs_ratio_dev` 0.037 / clip 5% already at step 1 (trainer vs sampler log-prob mismatch, concentrated in thinking tokens). `demo6` (02:21Z, from base): `--train_tokens answer` (PG only on the JSON action tokens after `</think>`, `trajectory_batch.answer_mask`; ~550 of 2,600 generated tokens per trajectory), LR 1e-6; everything else as demo5. After 2 steps: reward 0.101 → 0.116, grasps 3 → 5, lifts 0 → 2, `ratio_dev` 0.008, `mean_logp` flat. |
| 4d **demo6 result (first visible RL difference)** | DONE | 40 steps, 02:21Z–16:40Z (~21 min/step), task 6 "put the cream cheese in the bowl", 8 trials × G=12, from the base 2B-Thinking ckpt, answer-only PG, LR 1e-6. Training curve: reward 0.10 (steps 1–10 flat ≈0.11) → 0.17 (step 14) → 0.23 (20) → 0.36 (25) → 0.41 peak (32) → 0.33–0.40 plateau (33–40); per-step successes 0 → 1 (step 6) → 4 (20) → 14 (25) → 7–15 (25–40); `mean_logp` −0.055 → −0.025 (slow sharpening, no zero-variance groups). **Held-out-style eval** (same 8 scenes, 12 fresh rollouts each, T=1, 8 turns): base 0/96 success, 0 grasps, 12 reaches, reward 0.097 — step 35: 9/96, 44 grasps — **step 40: 11/96 (11.5%), 43 grasps, 29 lifts, reward 0.369, progress 0.528**; successes on 6 of 8 scenes (1,2,3,4,6,7; step 35 also solved 0 and 5). Final ckpt = step 40 (`gs://hengtaoguo-maxtext-euw4/checkpoints/rl_robotics/demo6/step_0040`; also steps 14/20/25/30/35 and `…/base/qwen3-vl-2b-thinking`). Videos: `videos/before_after/` (per-scene base \| RL pairs + `before_after_reel.mp4`), per-step bests in `videos/t6_demo6_step*/`. Caveat: this is in-distribution (the 8 training layouts of one task); generalisation to unseen trials/tasks not yet measured. |
| 4e **rollout speed-up (5×)** | DONE | Profiling on the real prompts (`29_sampler_profile.py`, `sweep_prefill.sh`): MuJoCo+render ~5% of wall; vLLM decode fast (1–3k tok/s); the cost was **multimodal prefill**: the MaxText↔vLLM adapter ran the vision encoder **eagerly, one image at a time** (~1–2 s/image), and vLLM only reuses encoder outputs via its per-image-hash encoder cache — every rendered frame is new, and restarts/updates reset the cache. Fix = **local delta #3**: `maxtext_vllm_adapter/multimodal.py` jits the encoder on `nnx.split` graphdef/state (`MAXTEXT_VLLM_JIT_VISION=0` restores eager). Cold prefill of 64 turn-8 requests 158 s → 2–4 s; full 96-episode eval 19 min → 3.7 min, identical quality. Sampler config knobs (`max_num_batched_tokens`, chunked-MM, seqs) made no difference. Plus **in-place weight sync** made reliable (`weights.py`: no mmap host buffers, `synchronize_device`, engine-level `reset_encoder_cache`, `MAXTEXT_RL_FREE_KV=0` keeps the KV cache; 12-swap stress test clean, 4–5 s per swap). Step time 21 → **4.6–5 min** with identical samples/turns/budgets. |
| 4f **demo7** (from demo6 step 40) | DONE (stopped at 13) | in-place sync, jitted encoder, `TURNS=10`, LR 1e-6, milestones straight to `gs://hengtaoguo-maxtext-euw4/checkpoints/rl_robotics/demo7/step_{0005,0010}` (`--ckpt_dir`). Success/96: 23 → 38 → 40 → **54 (step 4)** → 43 → 47 → 40 → 35 → 37 → 30 → 29 → 21 → 15 → stopped (reach stable, grasp/lift unlearning; parse/stall/clip/logp all normal ⇒ optimisation dynamics at LR 1e-6 once most groups contain successes). Best = step 4/5 (`demo7/step_0005` in GCS; eval 43–54/96 on the 8 training scenes at 10 turns). Next: LR 3e-7 + KL-to-reference + clip 0.1 for continued training from strong policies. |
| 4g **zero-shot transfer to new prompts** | DONE | Custom BDDL task (env `bddl_file` override; same scene + init states as task 6): **"Put the cream cheese on the plate"** (`configs/rl_robot/bddl/put_the_cream_cheese_on_the_plate.bddl`, episodes `libero_goal_cheese_plate_8.json`). Neither policy ever trained on it. 96 episodes, 10 turns: **base 1/96** (reach 16, grasp 5, lift 3) vs **RL demo7-step-5 34/96 (35%)** (reach 86, grasp 70, lift 61), best-of-12 succeeds on 8/8 scenes vs 1/8. Videos: `videos/plate_before_after/{stacks/trial0-7.mp4, plate_before_after_reel.mp4}` (vertical stacks, `stack_vertical.sh`). The pick-and-place skill transfers through the target hint; the loss vs the trained task is in the final placement (61 lifts → 34 placed). Also added: `shift` env perturbation for OOD layouts (`libero_goal_t6_shift.json`), LIBERO's own held-out trials move objects only 1–3 cm. **More prompts (same protocol, RL = demo7 step 5):** "on the stove" (`flat_stove_1_cook_region`): base 1/96 vs **RL 37/96 (39%)**, 8/8 scenes; "on top of the cabinet" (`wooden_cabinet_1_top_side` — NB LIBERO's cabinet `top_region` is the top *drawer interior*, the surface is `top_side`): base 0/96 vs **RL 13/96 (14%)**, 4/8 scenes (25 cm climb at the arm's reach limit; the other scenes stall at progress ~0.5 within 10 turns). Grasp 70–76% and lift ~60% on all three new prompts ⇒ the skill transfers, success is bounded by the placement difficulty. BDDL files in `configs/rl_robot/bddl/`, episode files `libero_goal_cheese_{plate,stove,cabinet}_8.json`, videos `videos/{plate,stove,cabinet}_before_after/`. `eval_new_prompts.sh` reproduces. |
| 4b videos | DONE | `rl_envs/libero/render_episode.py` (simulator venv) replays recorded native actions → MP4 (agentview \| wrist, caption); works on `collect_rollouts` trajectories and (from the next run on) the trainer's `episodes_stepNNNN.jsonl`, which now carries `actions`; sample: `/dev/shm/hengtaoguo/videos/probe2/*.mp4` |

### Throughput notes (2B, TP=2 on 2 v5p chips)
- Short contexts (probe): 2.8k tok/s aggregate at batch 32 once compiled. Long multi-image contexts in the real loop (3-10k tokens, 10-20 images, 64 concurrent): ~9 tok/s per sequence ≈ 580 tok/s aggregate — attention/KV-bound decode; the per-turn wall is flat ~120 s for ~1.1k tokens. Levers: fewer thinking tokens (think cap 512 → demo2), fewer turns, smaller G; deeper vLLM-TPU tuning (page size, `max_num_batched_tokens`, chunked-MM flag) not yet explored.
- Simulator: 5 s median / 8 s p90 per call with 32 workers (replay + render) — not the bottleneck.
- **Step-time breakdown (demo3, 64 traj × ≤6 turns, think cap 512):** rollout 563 s (83%) + optimizer 26 s (4%; 32 micro-batches, ~170k tokens) + restart sync 86 s (13%) = 675 s. Inside the rollout: 5.7 turns/traj, ~577 generated tokens/turn (87% hit the think cap → budget-forced), ~3k prompt tokens of which ~92% prefix-cached; per-turn wait 94 s (turn 1) → 33 s (turn 6) as the pool thins. Decode at 64 concurrent ≈ 580 tok/s ≈ 9 tok/s/seq is the bottleneck; levers: think cap 256, fewer turns, `--hbm 0.8` + `max_model_len 8192` (demo4), sync every 2 steps.

### Weight hand-off: two modes (`--sync_mode`)
- `restart` (default, robust): trainer writes a MaxText params checkpoint (`<run>/ckpt/step_NNNN/0/items`, `save_params_to_path`, same layout as the HF→MaxText converter), writes its path into `CKPT_POINTER`, POSTs `/shutdown`; `21_rollout_server.sh` restarts the sampler on it (~85 s incl. JIT warm-up with the persistent compile cache); trainer waits until `/health` reports that `load_parameters_path`.
- `inplace`: `/update_weights` swaps arrays in the running engine (`weights.reload_into_runner`, inside tpu_inference's `start_weight_update`/`finish_weight_update`); ~3-12 s, but twice followed by a libtpu `vfio ioctl` DMA fault minutes later (bug 18) → not used for the demo.

### Code map (local, branch `hengtaoguo-rl`)
| Path | Role |
| --- | --- |
| `src/maxtext/integration/vllm/maxtext_vllm_adapter/{adapter,multimodal}.py` | +`get_placeholder_str` (vLLM chat renderer image placeholders) |
| `src/maxtext/rl_envs/protocol.py` | system prompt rendering, turn text, `extract_action` (last ```json after `</think>`), `check_action` (schema, missing quantity = 0) |
| `src/maxtext/rl_envs/prompts/*.md` | robot protocol prompt (with a concrete example action) and LIBERO facts |
| `src/maxtext/rl_envs/episode.py`, `episodes.py` | trajectory record / end reasons; episode files → env args |
| `src/maxtext/rl_envs/sim/{pool,worker,schemas}.py` | `SimulatorPool` (trainer side, asyncio, unix-socket pipes, restart on error/timeout) and the worker loop (simulator venv) |
| `src/maxtext/rl_envs/libero/{env,controller}.py` | `LiberoEnv` stateless replay env; `MotionController` (PEAR's motion law, ported) |
| `src/maxtext/rl_envs/family.py`, `checker.py` | `EnvFamily` (prompts + pool, `open`/`step`, call log) and the CLI smoke |
| `src/maxtext/trainers/post_train/rl/robot/rollout_server.py` | FastAPI over vLLM `AsyncLLM` + MaxText adapter: `/generate` takes **compact token ids** (one `<\|image_pad\|>` per image, vLLM expands) + PNGs, returns ids/logprobs/`num_prompt_tokens`; `/update_weights` stub for phase 3. Frontend pins JAX to CPU (process-local), engine core is **spawned** |
| `.../robot/conversation.py` | HF-processor tokenization: template rendered once, then token-level growth (`user_turn` fragment = `\n<\|im_start\|>user…<\|im_end\|>\n` + generation prompt `<\|im_start\|>assistant\n<think>\n`); `expand_image_tokens` for the trainer; `forced_answer_ids` |
| `.../robot/agent_loop.py` | `AgentLoop` (PEAR turn structure, budget forcing, parity assert, turn log) + `collect` (G per spec, semaphore) |
| `.../robot/collect_rollouts.py` | CLI: baseline / eval / offline trajectory dumps (`trajectories.jsonl`, `summary.json`) |
| `src/maxtext/configs/rl_robot/episodes/*.json` | episode files (smoke, probe, t0_8, demo, val) |
| `src/maxtext/rl_envs/libero/progress.py` | `ProgressTracker`: dense goal progress ∈ [0,1] per BDDL predicate (Open/Turnon: ½ reach + ½ joint travel; On/In: ½ reach + ½ object→target), mean over predicates; `EnvResult.progress` |
| `src/maxtext/layers/encoders.py` | **local delta #2**: `VisionEncoder.__call__` takes `(B, N, C, T, H, W)` → `(B, N·K, D)` embeddings / deepstack feats (several images per sequence) |
| `.../robot/trajectory_batch.py` | `featurize` (expand image pads, pixel values per image `(C, T·tps, H·p, W·p)`), `collate` (seq/image buckets, M-RoPE positions via `get_rope_index`) |
| `.../robot/train_grpo_robot.py` | the loop: collect → group advantages (mean/std, zero-variance groups dropped) → token-mean PPO-clip PG over generated tokens (sampler logprobs as old) → AdamW (optax) → `save_flat_params` → `/update_weights`; `--dry_run_rollouts` trains from a `trajectories.jsonl` |
| `.../robot/weights.py` | flat `.npy` param hand-off keyed by NNX path (`param_key`), `reload_into_runner` runs in the vLLM worker (`collective_rpc`) and rebinds `runner.state` + `refresh_state_leaves()` |
| `src/maxtext/configs/post_train/rl_robot.yml` | MaxText side of the trainer: fsdp 2, batch 1/device, 16k, fp32 weights / bf16 compute, remat full, AdamW 1e-6 constant |

### Reward & environment knobs (after probe2 / demo2)
- **Privileged target** (`LiberoEnv.EXPOSE_TARGET`, env `MAXTEXT_RL_EXPOSE_TARGET=0` to disable): the state gets a read-only `"target": {x, y, z}` part — the first goal predicate's object/region site in the arm's frame (cm) — explained in the LIBERO environment prompt. PEAR withholds it; the 2B cannot localize the target from 256² frames and otherwise learns to stand still.
- **Stall penalty** (`--stall_penalty`, default 0.1 in the trainer): subtracted × (no-op turns / turns); a no-op = a parsed action that executed ≤ 2 native steps.
- Reward = success + `progress_weight`·max_progress (0 if success) + `format_reward` (every answer parsed). probe2 (task 0, 8 trials × 8, think_cap 1024): rewards 0.004–0.112, best progress 0.22, all 8 groups with variance, 85% of turns budget-forced, 1069 s for 64 trajectories (≈570 gen tok/s — to profile).
- `DELTA_LIMITS` clip each action to ±10 cm / ±0.5 rad (the 2B wrote absolute poses as deltas).
- Prompt: deltas spelled out with a worked example (`x = 44.3` + 5 → 49.3), gripper-down / z-toward-table facts, clipping limits.

### Zero-shot baseline, Qwen3-VL-2B-Thinking (probe1: libero_goal tasks 0-1 × trials 0-3 × G=4, 256² frames, think_cap 1536 + budget forcing, budget 12k, ≤16 turns)
| metric | value |
| --- | --- |
| success | **0 / 32** (no group with reward variance) |
| end reasons | budget 22, env (300 native steps spent) 7, parse 2, turns 1 |
| turns / episode | 9.25 (max 16); generated tokens / episode 9.5k (max 10.8k); context max 13.2k |
| per-turn | 1026 gen tokens mean; thinking closed by itself 55%, forced 40%; action parsed 93.6% |
| wall | 689 s for 32 trajectories at concurrency 32 (≈440 generated tok/s aggregate — vLLM throughput to be profiled) |
| behaviour | reasons about the scene but confuses deltas with absolute poses (`{"arm": {"x": 91.3, …}}`), or only toggles the gripper; without budget forcing 3/4 turns never closed `<think>` within 4k |

## 3. Bugs & resolutions
| # | Symptom | Cause | Fix |
| --- | --- | --- | --- |
| 1 | `ModuleNotFoundError: tokamax._src.ops.experimental.gmm_v2` when vLLM starts in `venv1` | `venv1` has tpu-inference @ b67ae5f (pins tokamax 0.0.13) but tokamax 0.0.17 (maxtext[tpu] pin) | dedicated sampler venv `/dev/shm/venvs/venv_vllm` built by `scripts/03_make_venv_vllm.sh` with MaxText's pinned vllm/tpu-inference |
| 2 | EngineCore segfault right after `parallel_state` init | vLLM forks the engine core after JAX/TPU was initialized in the parent | `VLLM_ENABLE_V1_MULTIPROCESSING=0` (+ `SKIP_JAX_PRECOMPILE=1`), as MaxText's RL scripts do |
| 3 | `Resource axis: attn_dp ... not found in mesh: ('data','model')` | tpu-inference builds a legacy 2D mesh unless `NEW_MODEL_DESIGN=1`; MaxText's `vllm.yml` rules need the full mesh | `NEW_MODEL_DESIGN=1 MODEL_IMPL_TYPE=flax_nnx` (what `vllm_decode.main` sets) |
| 4 | `LLM.chat`: `VllmCompatibleMaxTextForCausalLM has no attribute get_placeholder_str` | vLLM's chat renderer asks the model class for image placeholder text; the MaxText wrapper lacked it | **local MaxText delta**: `MaxTextForCausalLM.get_placeholder_str` → `MultimodalHandler.placeholder_str` (Qwen3-VL: `<\|vision_start\|><\|image_pad\|><\|vision_end\|>`), `maxtext_vllm_adapter/{adapter,multimodal}.py` |
| 5 | Fix 4 had no effect at first | `install_tpu_post_train_extra_deps` installs the adapter as a non-editable snapshot; the plugin entry point loaded that copy | reinstall the adapter editable (now in `03_make_venv_vllm.sh`) |
| 6 | `SLICE_FAILURE_INIT_ERROR` with `TPU_VISIBLE_CHIPS=0,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,1,1` | chips 0/1 are y-adjacent on this v5p-8 (coords (0,0,0),(0,1,0)); `2,1,1` and `0,2` splits are invalid | bounds `1,2,1` for chips `0,1` and `2,3` (probed with `scripts/05_probe_split.py`) |
| 7 | LIBERO editable install left no `libero` module | setuptools' default editable finder | `-C editable_mode=compat` (as PEAR) |
| 8 | robosuite `ValueError: invalid literal for int() ... ''` in `egl_context.py` | it parses `CUDA_VISIBLE_DEVICES=""` as a device list unless `MUJOCO_EGL_DEVICE_ID` is set | `MUJOCO_EGL_DEVICE_ID=0` (+ `EGL_PLATFORM=device`) in `LiberoEnv.worker_env` |
| 9 | rollout server: EngineCore exit −11 | `AsyncLLM` always runs the engine core in a subprocess (`VLLM_ENABLE_V1_MULTIPROCESSING=0` only affects sync `LLM`); forked after JAX init | `VLLM_WORKER_MULTIPROC_METHOD=spawn` |
| 10 | spawned EngineCore: `open(/dev/vfio/N): Device or resource busy` | the frontend process had initialized the TPU (MaxText `pyconfig`) | `jax.config.update("jax_platforms", "cpu")` in the frontend (process-local; the env var would be inherited) |
| 11 | `prompt length mismatch: sent 742 ids, the sampler saw 868` | vLLM token-id prompts take **one** `<\|image_pad\|>` per image and expand it themselves; we had pre-expanded (64/image) | compact ids are canonical in `Trajectory`; `image_tokens` per image; trainer expands with `expand_image_tokens`; parity asserted against vLLM's `num_prompt_tokens` |
| 12 | `pkill -f rollout_server` killed the SSH session | the pattern matched the shell's own command line | use `pkill -f "[r]ollout_server --model"` |
| 13 | trainer: `flax.errors.TraceContextError: Cannot mutate RngCount from a different trace level` inside `value_and_grad` | non-differentiable NNX variables keep the outer trace | reset stale `_trace_state` on variables after `nnx.merge` inside the loss (same workaround as `train_sft.py`) |
| 14 | `'cosine_learning_rate_final_fraction' not in ...` | pyconfig rejects unknown keys | the key is `learning_rate_final_fraction` |
| 15 | `/update_weights`: `Object of type <class 'function'> is not serializable` | `collective_rpc` ships the callable to the engine-core process | `VLLM_ALLOW_INSECURE_SERIALIZATION=1` (pickle; local trusted server) |
| 16 | killing the frontend left `VLLM::EngineCore` holding chips 2-3 (`Device or resource busy` on restart) | spawned engine core is a separate process | `scripts/stop_rollout_server.sh` kills both; the launcher loop also `pkill`s it |
| 17 | sampler ~15 tok/s per sequence at first | JIT compiles per (prompt-length, image-count) bucket with `SKIP_JAX_PRECOMPILE=1` | warm: 2.8k tok/s aggregate at batch 32 (text and 2-image alike); compile cache amortizes across steps |
| 18 | engine core died twice with `INVALID_ARGUMENT: ioctl failed; when mapping addr ... /dev/vfio/vfio` during a D2H `device_get` (both times minutes after an `/update_weights`; not reproducible in a bisect) | unknown (libtpu DMA mapping; suspect freed/reallocated param buffers outside tpu_inference's update session) | weight swap now inside `start_weight_update(free_kv_cache=True)` … `finish_weight_update()` with `reset_prefix_cache` before/after; server watchdog exits on a dead engine, launcher restarts it, client retries + `wait_ready`, trainer re-pushes weights when `weights_version` reset |
| 19 | ssh session died (exit 255) when stopping the sampler | `pkill -f rollout_server` / `pkill -f 21_rollout_server.sh` also match the ssh command line that ran them | `scripts/reset_sampler.sh` (pgrep on exact patterns, `bash scripts/21_rollout_server.sh`, `rollout_server --model_name`); never pkill from an inline ssh command whose text contains the pattern |
| 20 | demo2: policy collapsed to no-op | progress-only shaping without target information → standing still beat the group average | privileged `target` part (`MAXTEXT_RL_EXPOSE_TARGET=0` disables) + stall penalty |
| 21 | target flapped waypoint ↔ grasp point across turns | stateless replay rebuilt the tracker every turn | `tracker.note()` during replay makes reached stages sticky |
| 22 | oracle (task 8) closed on nothing / (task 6) closed beside the box | rim point chosen along base-x where the fingers close along the rim tangent; `rbound`-based radius (box diagonal) triggered the rim branch for a 4-cm box; fixed +3 cm grasp height above a 1.8-cm box | rim point along the measured finger axis; width/height from the collision boxes (`_body_extent_along`); grasp z = top − 1.2 cm clamped |
| 23 | task 8: hand stops 4 cm above the bowl rim | `gripper0_hand_collision` hits `wooden_cabinet_1_g4` / `wine_rack_1_g5` (contact probe) | task parked; a 90° wrist yaw would be needed |
| 24 | demo5: ~half of the episodes ended on `parse: unknown parts ['target']` | the model echoes the read-only `target` part inside its action JSON | `protocol.check_action` ignores `READ_ONLY_PARTS = ("target",)` |
| 25 | demo5: ~48% of first turns generate `<|im_end|>` as the first token (`gen_tokens 1`) | **vLLM-TPU prefix-cache corner case**: identical prompts within a group → prompt fully cached except its last token (`prompt 1041, cached 1040`; 16-token blocks). demo4's prompt was 966 tokens (max hit 960) and never failed | `Conversation._avoid_bad_length`: pad the user text with newlines until (context + segment) expanded length ≠ 1 mod 16, every turn; smoke: 0/24 EOS, 48/48 parsed |
| 26 | demo4 steps took ~15 min instead of ~7 despite 44% fewer generated tokens | not the sampler config (reverting hbm/max_model_len changed nothing); best explanation: with think cap 256 all sequences hit the cap in lock-step → 64 prefills + 64 short answer requests + a simulator phase during which the TPU idles, per turn; demo3 amortized that over 2× more decode tokens | demo5 oversubscribes: 96 trajectories against 64 sampler slots + 48 sim workers; `swap_sampler_loop.sh` changes sampler flags at the next sync without interrupting training |
| 27 | policy quality declines after a few GRPO steps in every run (demo3–5) | gradient dominated by thinking tokens (noise w.r.t. the reward) at LR 2e-6, entropy collapse (`mean_logp` ↑); trainer/sampler log-prob mismatch 0.037 mean abs ratio dev on thinking tokens vs 0.008 on answer tokens | demo6: answer-only loss mask + LR 1e-6; TODO: offline per-token parity check of MaxText vs vLLM log-probs on long thinking spans (bf16 attention?) |
| 28 | lessons (demo3→demo6) | — | (1) oracle-validate task feasibility and reward monotonicity before RL; (2) measure geometry from collision geoms, not library metadata; (3) every discrete decision (close, lift) needs its own reward stage; (4) privileged hints turn a perception problem into instruction following for a 2B VLM; (5) watch `end_reasons`/`turn_parsed_rate` per step — two pipeline bugs silently halved the data; (6) train only on the action tokens: thinking tokens dominated the gradient and caused the decline in demo3–5; (7) 1-minute smoke collect after any prompt change (vLLM-TPU cached-prompt EOS bug at length ≡ 1 mod 16). |
| 29 | sampler engine died after in-place update: `AssertionError: Encoder cache miss` | worker-level `reset_encoder_cache()` desyncs the scheduler's encoder-cache bookkeeping | call engine-level `AsyncLLM.reset_encoder_cache()` after the update instead |
| 30 | `ValueError: Number of devices 1 must equal the product of mesh_shape` on sampler start | a driver script exported `JAX_PLATFORMS=cpu` (for its client) and it leaked into the spawned engine core | set `JAX_PLATFORMS=cpu` per command only; never export it in a shell that launches the sampler |
| 31 | ssh sessions dying (exit 255) when running stop scripts | `pgrep -f <pattern>` matches the ssh `bash -c` command line if the pattern text appears in it | keep kill patterns inside scripts (`stop_trainer.sh`, `stop_all_sampler.sh`, `reset_sampler.sh`) and never mention them in the same ssh command |
| 32 | two sampler restart loops killing each other's engine core | a half-killed sweep left its `21_rollout_server.sh` loop alive | `stop_all_sampler.sh` kills loops, servers, engine cores and drivers before any restart |

## 4. Reproduction commands
```bash
# convert (CPU)
bash ~/projects/rl_robotics/scripts/00_convert_qwen3_vl_thinking.sh 2b   # or 4b
# logits check (CPU, HF golden with image + MaxText KL)
bash ~/projects/rl_robotics/scripts/02_logits_check.sh 2b
# sampler venv (once; /dev/shm, rebuild after reboot)
bash ~/projects/rl_robotics/scripts/03_make_venv_vllm.sh
# vLLM multi-image multi-turn smoke on chips 2-3 (env_vllm.sh sets venv, NEW_MODEL_DESIGN, no-fork, chip split)
source ~/projects/rl_robotics/scripts/env_vllm.sh && $PY ~/projects/rl_robotics/scripts/01_vllm_mm_smoke.py --size 2b --tp 2 --max_tokens 8192
# trainer-side process on chips 0-1: TPU_VISIBLE_CHIPS=0,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,2,1 TPU_PROCESS_BOUNDS=1,1,1
# LIBERO simulator venv (once; /dev/shm) and the pool smoke (trainer side venv1, workers venv_libero)
bash ~/projects/rl_robotics/scripts/10_make_venv_libero.sh
WORKERS=4 EPISODES=4 bash ~/projects/rl_robotics/scripts/11_libero_check.sh   # frames + records in /dev/shm/hengtaoguo/libero_check
# rollout server (sampler venv, chips 2-3; SIZE=2b|4b) and a rollout collection / baseline (trainer side, CPU)
nohup bash ~/projects/rl_robotics/scripts/21_rollout_server.sh > ~/projects/rl_robotics/logs/21_rollout_server.log 2>&1 &
EPISODES=.../episodes/libero_goal_probe.json OUT=/dev/shm/hengtaoguo/rollouts/probe1 G=4 CONC=32 WORKERS=16 \
  bash ~/projects/rl_robotics/scripts/22_collect.sh --think_cap 1536
python3 ~/projects/rl_robotics/scripts/show_turns.py "/dev/shm/hengtaoguo/rollouts/probe1/logs/turns_*.jsonl"   # per-turn view
# trainer dry run from saved rollouts (chips 0-1; fake rewards; --dry_run_sync 1 also hands weights to the server)
RUN=dry_run NTRAJ=8 bash ~/projects/rl_robotics/scripts/30_train_dry_run.sh
# the real loop (server must be up): trainer on chips 0-1, sampler on 2-3, LIBERO workers on CPU
RUN=demo1 STEPS=30 PROMPTS=8 G=8 CONC=64 WORKERS=32 TURNS=8 THINK_CAP=1024 PW=0.5 FR=0.05 bash ~/projects/rl_robotics/scripts/31_train.sh
# stop the sampler (frontend + spawned engine core)
bash ~/projects/rl_robotics/scripts/stop_rollout_server.sh
# metrics: /dev/shm/hengtaoguo/runs/<RUN>/metrics.jsonl, episodes_stepNNNN.jsonl, turns/, ckpt/step_NNNN, weights/step_NNNN
python3 ~/projects/rl_robotics/scripts/show_metrics.py /dev/shm/hengtaoguo/runs/demo2/metrics.jsonl
# videos (simulator venv): best-k + worst episode of a step
LIBERO_CONFIG_PATH=/dev/shm/venvs/venv_libero/etc/libero PYTHONPATH=~/projects/maxtext/src /dev/shm/venvs/venv_libero/bin/python \\
  -m maxtext.rl_envs.libero.render_episode --records /dev/shm/hengtaoguo/runs/demo2/episodes_step0040.jsonl --out_dir /dev/shm/hengtaoguo/videos/demo2_s40 --top 3
```

## 5. Measurements (2B-Thinking, 256² frames = 64 tokens/image, fake frames)
| run | turn | prompt tok | cached | gen tok | tok/s | closed `</think>` | ```json |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TP=1, 1k cap | 0/1/2 | 388 / 1644 / 2900 | 0 / 384 / 1632 | 1024 ×3 | 21 / 39 / 156 | no | no |
| TP=2 (chips 2-3, trainer holder on 0-1), 8k cap | 0 | 388 | 0 | 8192 | 87 | no | no |
| | 1 | 8812 | 384 | 861 | 34 | yes | yes |
| | 2 | 9067 | 8800 | 480 | 88 | yes | yes |

Findings: engine up in ~40-70 s; prefix caching works across turns (the PEAR pattern); the 2B-Thinking model ruminates for
>8k tokens on the first turn and ~0.5-1k afterwards; it copied the prompt's `<action>` placeholder literally inside the
json fence (PEAR's regex `\`\`\`json\s*(\{.*?\})\s*\`\`\`` would reject that) → the demo prompt should show a concrete
example action; a per-turn `max_tokens` cap (e.g. 4k) ending the episode as a parse failure is the natural penalty.

## 6. demo6 — per-step training record, reproduction and artifacts

Run: `demo6`, 2026-11-25 02:21Z–16:40Z on `hengtaoguo-dev-v5p2` (trainer chips 0-1, vLLM sampler chips 2-3, 48 MuJoCo workers).
Task: LIBERO-Goal task 6 "put the cream cheese in the bowl", trials 0-7. Policy: Qwen3-VL-2B-Thinking (base HF ckpt converted to MaxText).
Per step: 8 scenes × G=12 = 96 trajectories, ≤8 turns, think cap 256 (budget-forced), concurrency 96, GRPO with group-normalised
advantages, PPO clip 0.2, **policy gradient on answer tokens only**, LR 1e-6 (AdamW), grasp-stage shaping + privileged `target`/`grip` hint,
reward = success + 0.5·max-progress + 0.05·format − 0.1·stall-fraction. Columns: counts out of 96 trajectories per step
(at box = max-progress ≥ 0.39, grasped ≥ 0.59, lifted ≥ 0.65); `mean_logp` = mean log-prob of the trained (answer) tokens.

| step | reward | progress | at box | grasped | lifted | success | mean_logp | step min |

|---|---|---|---|---|---|---|---|---|

| 1 | 0.101 | 0.121 | 13 | 3 | 0 | 0 | -0.052 | 22.9 |

| 2 | 0.116 | 0.158 | 17 | 5 | 2 | 0 | -0.055 | 22.3 |

| 3 | 0.094 | 0.112 | 10 | 1 | 0 | 0 | -0.055 | 22.7 |

| 4 | 0.110 | 0.143 | 14 | 5 | 0 | 0 | -0.049 | 22.1 |

| 5 | 0.111 | 0.143 | 12 | 3 | 0 | 0 | -0.046 | 22.7 |

| 6 | 0.108 | 0.135 | 15 | 5 | 1 | 1 | -0.052 | 22.6 |

| 7 | 0.109 | 0.137 | 16 | 4 | 0 | 0 | -0.047 | 21.9 |

| 8 | 0.129 | 0.172 | 17 | 7 | 2 | 1 | -0.043 | 22.5 |

| 9 | 0.112 | 0.146 | 13 | 6 | 0 | 0 | -0.049 | 22.4 |

| 10 | 0.118 | 0.161 | 19 | 3 | 0 | 0 | -0.048 | 22.1 |

| 11 | 0.132 | 0.165 | 20 | 6 | 4 | 2 | -0.042 | 21.6 |

| 12 | 0.126 | 0.171 | 22 | 7 | 2 | 0 | -0.040 | 21.5 |

| 13 | 0.137 | 0.197 | 25 | 6 | 0 | 0 | -0.040 | 21.5 |

| 14 | 0.165 | 0.231 | 29 | 9 | 3 | 2 | -0.036 | 21.0 |

| 15 | 0.152 | 0.216 | 28 | 8 | 2 | 1 | -0.032 | 20.9 |

| 16 | 0.167 | 0.232 | 30 | 8 | 4 | 2 | -0.038 | 21.1 |

| 17 | 0.191 | 0.275 | 35 | 13 | 6 | 3 | -0.039 | 21.6 |

| 18 | 0.193 | 0.281 | 35 | 13 | 7 | 3 | -0.030 | 21.0 |

| 19 | 0.184 | 0.289 | 41 | 15 | 4 | 1 | -0.029 | 21.5 |

| 20 | 0.232 | 0.352 | 46 | 19 | 7 | 4 | -0.034 | 21.2 |

| 21 | 0.237 | 0.371 | 50 | 21 | 8 | 3 | -0.035 | 21.5 |

| 22 | 0.290 | 0.441 | 59 | 32 | 16 | 6 | -0.031 | 21.7 |

| 23 | 0.302 | 0.460 | 64 | 36 | 18 | 7 | -0.032 | 21.3 |

| 24 | 0.304 | 0.450 | 57 | 35 | 18 | 8 | -0.029 | 21.8 |

| 25 | 0.363 | 0.501 | 68 | 40 | 22 | 14 | -0.032 | 21.1 |

| 26 | 0.343 | 0.525 | 72 | 43 | 21 | 8 | -0.031 | 21.1 |

| 27 | 0.344 | 0.515 | 70 | 43 | 25 | 9 | -0.028 | 21.3 |

| 28 | 0.371 | 0.532 | 70 | 47 | 28 | 13 | -0.024 | 20.7 |

| 29 | 0.383 | 0.548 | 71 | 46 | 25 | 13 | -0.028 | 25.0 |

| 30 | 0.362 | 0.517 | 66 | 40 | 21 | 12 | -0.026 | 20.7 |

| 31 | 0.355 | 0.532 | 79 | 45 | 21 | 9 | -0.027 | 20.6 |

| 32 | 0.409 | 0.572 | 77 | 52 | 34 | 15 | -0.024 | 20.7 |

| 33 | 0.361 | 0.525 | 72 | 43 | 21 | 11 | -0.027 | 20.7 |

| 34 | 0.395 | 0.561 | 73 | 51 | 27 | 14 | -0.024 | 20.9 |

| 35 | 0.388 | 0.539 | 76 | 35 | 22 | 14 | -0.028 | 20.6 |

| 36 | 0.349 | 0.492 | 64 | 38 | 25 | 11 | -0.026 | 20.6 |

| 37 | 0.400 | 0.554 | 74 | 44 | 26 | 15 | -0.024 | 20.1 |

| 38 | 0.373 | 0.528 | 72 | 43 | 23 | 12 | -0.027 | 20.3 |

| 39 | 0.329 | 0.495 | 67 | 38 | 17 | 7 | -0.026 | 20.0 |

| 40 | 0.339 | 0.491 | 62 | 34 | 20 | 9 | -0.026 | 20.2 |


Evaluation (fresh 96 rollouts per policy, same 8 scenes, same settings): base 0/96 success, 0 grasps, reward 0.097 ·
step 35: 9/96, reward 0.350 · **step 40: 11/96 (11.5%), 43 grasps, 29 lifts, reward 0.369, progress 0.528** (successes on scenes 1,2,3,4,6,7).
Caveat: in-distribution (the 8 training layouts of one task); unseen trials/tasks not yet evaluated.

### Reproduce (on the VM; all paths as in §4)
```bash
# 0. one-off setup (done): base ckpt + venvs
bash scripts/00_convert_qwen3_vl_thinking.sh 2b        # -> /dev/shm/checkpoints/qwen3-vl-2b-thinking/unscanned/0/items
bash scripts/03_make_venv_vllm.sh; bash scripts/10_make_venv_libero.sh
# 1. sampler on the base checkpoint (restart loop; honours /dev/shm/hengtaoguo/runs/CKPT_POINTER written by the trainer)
HBM=0.6 MAX_MODEL_LEN=16384 bash scripts/reset_sampler.sh      # ~100 s until /health is ok
# 2. (recommended after any prompt change) 1-minute smoke collect: turn-1 EOS / parse check
EPISODES=/dev/shm/hengtaoguo/t6_2.json OUT=/dev/shm/hengtaoguo/rollouts/smoke_t6 G=12 CONC=24 WORKERS=8 TURNS=2 \
  bash scripts/22_collect.sh --think_cap 256 --progress_weight 0.5 --format_reward 0.05 --stall_penalty 0.1
# 3. train (== demo6)
RUN=demo6 EPISODES=$MT/src/maxtext/configs/rl_robot/episodes/libero_goal_t6_8.json STEPS=40 PROMPTS=8 G=12 CONC=96 WORKERS=48 \
  TURNS=8 THINK_CAP=256 LR=1.0e-6 PW=0.5 FR=0.05 SAVE_EVERY=5 \
  nohup bash scripts/31_train.sh --stall_penalty 0.1 --train_tokens answer > logs/31_train_demo6.log 2>&1 &
# 4. monitor
python3 scripts/step_table.py demo6                # the table above
bash scripts/status.sh demo6                       # trainer/sampler health, action stats
# 5. evaluate checkpoints head-to-head (restarts the sampler on each, 96 rollouts each)
bash scripts/eval_chain.sh step40=/dev/shm/hengtaoguo/keep/demo6_step_0040/0/items base=/dev/shm/checkpoints/qwen3-vl-2b-thinking/unscanned/0/items
# 6. videos: best episode per scene, before vs after, and the side-by-side reel
/dev/shm/venvs/venv_libero/bin/python scripts/render_before_after.py /dev/shm/hengtaoguo/rollouts/eval_base \
  /dev/shm/hengtaoguo/rollouts/eval_step40 /dev/shm/hengtaoguo/videos/before_after
bash scripts/make_reel.sh /dev/shm/hengtaoguo/videos/before_after      # -> before_after_reel.mp4 (needs ffmpeg)
# stop everything
bash scripts/stop_trainer.sh; bash scripts/stop_rollout_server.sh
```
(`$MT` = `/home/hengtaoguo_google_com/projects/maxtext`; scripts live in `/home/hengtaoguo_google_com/projects/rl_robotics/scripts`;
`SAVE_EVERY` keeps fp32 flat params under `runs/<run>/weights/step_N`, the sampler hand-off ckpts under `runs/<run>/ckpt/` are rolling (last 2).)

### Artifacts
| what | where |
|---|---|
| checkpoints (MaxText params, `load_parameters_path` format) | `gs://hengtaoguo-maxtext-euw4/checkpoints/rl_robotics/demo6/step_{0014,0020,0025,0030,0035,0040}/0/items`; base: `…/rl_robotics/base/qwen3-vl-2b-thinking/unscanned/0/items`; VM copies in `/dev/shm/hengtaoguo/keep/` |
| training record | `/dev/shm/hengtaoguo/runs/demo6/{metrics.jsonl, episodes_step0001-0040.jsonl (with native actions), turns/*.jsonl}` |
| evaluations | `/dev/shm/hengtaoguo/rollouts/eval_{base,step35,step40}/{episodes.jsonl, trajectories.jsonl (token ids + PNG frames), summary.json}` |
| before/after videos | VM `/dev/shm/hengtaoguo/videos/before_after/{before,after}/libero_goal_t6_trial{0-7}_*.mp4`; local artifact dir `videos/before_after/` with `pairs/trial{0-7}.mp4` (base ‖ RL) and `before_after_reel.mp4` |
| per-step best episodes | `videos/t6_demo6_step{02,06,08,11,15,20}/` (local artifact dir and VM `/dev/shm/hengtaoguo/videos/`), pre-RL probe `videos/t6_base/` |
| code (local MaxText deltas, uncommitted) | `src/maxtext/rl_envs/**`, `src/maxtext/trainers/post_train/rl/robot/**`, `src/maxtext/configs/{post_train/rl_robot.yml, rl_robot/episodes/*}`, `layers/encoders.py`, `integration/vllm/maxtext_vllm_adapter/{adapter,multimodal}.py`; scratch copies in the conversation artifact `scratch/` |

---

## 9. Fresh 50-Step Run (`demo9` / `demo9b`) & Held-Out / Zero-Shot Evaluation

### Training Setup & Stability Fixes
- **Task:** Real LIBERO-Goal Task 6 (`put the cream cheese in the bowl`, init states `0–7` only; states `8–49` kept strictly unseen).
- **Throughput & Recipe:** `MAX_NUM_SEQS=96` one-pass on vLLM-TPU with **jitted JAX vision encoder** (`maxtext_vllm_adapter/multimodal.py`) + **5s in-place weight swap** (`MAXTEXT_RL_FREE_KV=0`, engine-level `AsyncLLM.reset_encoder_cache()`, non-mmap host buffers) → **~4.9 min/step** (4.3× faster than `demo6`'s 21 min/step).
- **LR & Regularization:** `--train_tokens answer`, `--clip_eps 0.15`, 10 turns, `think_cap=256`, `answer_tokens=256`, cosine LR `1e-6 → 2e-7` over 50 steps, direct Orbax→GCS milestones every 5 steps (`--ckpt_dir`).
- **Bug #33 (`/dev/shm` full at step 20):** Step 20 rollouts & GRPO update succeeded (`demo9/weights/latest` intact), then crashed writing a duplicate 8 GB local flat milestone (`OSError: 2097152 requested and 1396704 written`). **Permanent fix:** patched `train_grpo_robot.py` to skip local flat milestones whenever `--ckpt_dir` is set, converted `demo9/weights/latest` → Orbax via `scripts/flat_to_ckpt.py` (`721/721` leaves), uploaded `demo9/step_0020`, and resumed seamlessly as `demo9b` (global steps 21–50, LR `7.7e-7 → 2e-7`). `/dev/shm` stayed flat at **34%** for all 30 remaining steps.

### 50-Step Milestones (`demo9` steps 1–20 + `demo9b` steps 21–50)
- Trajectory: `0/96 (0%)` → step 15 `5/96 (5.2%)` → step 21 `14/96 (14.6%)` → step 30 `35/96 (36.5%)` → **step 38 peak `49/96 (51.0%)`, reward `0.676`, progress `0.753`, 62 grasps / 58 lifts** → step 40 `33/96 (34.4%)` → step 50 `32/96 (33.3%)`.
- `mean_logp` stayed rock-steady (`-0.034` to `-0.039`) with **zero late-stage collapse**.
- **GCS Checkpoints (all 10 milestones):** `gs://hengtaoguo-maxtext-euw4/checkpoints/rl_robotics/demo9/step_{0005,0010,0015,0020}/0/items` and `gs://hengtaoguo-maxtext-euw4/checkpoints/rl_robotics/demo9b/step_{0005,0010,0015,0020,0025,0030}/0/items`.

### Held-Out & Cross-Suite Zero-Shot Evaluation: Base CKPT vs RL CKPT (Step 40 = `demo9b/step_0020`)
Run via `scripts/eval_demo9_step40.sh` (96 episodes per benchmark, identical prompts/cameras/turns):

| Benchmark | Transfer Type | Base CKPT | RL CKPT (Step 40) | Gain |
|---|---|---|---|---|
| `libero_goal` T6 Held-Out (`states 8–23`, 10 turns) | In-task unseen official states | `1/96 (1.0%)` · 1/16 scenes · 10 grasp / 3 lift · prog `0.164` | **`30/96 (31.2%)`** · **15/16 scenes** · 51 grasp / 34 lift · prog `0.607` | **30×** (`3.7×` prog) |
| `libero_goal` T6 OOD Shift (`±6–8 cm` offsets, 10 turns) | Spatial OOD perturbation | `1/96 (1.0%)` · 1/24 layouts · 4 grasp / 4 lift · prog `0.152` | **`26/96 (27.1%)`** · **13/24 layouts** · 66 grasp / 32 lift · prog `0.628` | **26×** (`4.1×` prog) |
| `libero_object` T1 (`cream cheese → basket`, 12 turns) | Zero-shot unseen scene + container | `0/96 (0.0%)` · 0/8 scenes · 2 grasp / 1 lift · prog `0.107` | **`4/96 (4.2%)`** · **3/8 scenes** · 17 grasp / 11 lift · prog `0.403` | **0% → 4.2%** (`3.8×` prog) |
| `libero_object` T6 (`butter → basket`, 12 turns) | Zero-shot unseen object + scene + container | `0/96 (0.0%)` · 0/8 scenes · 3 grasp / 2 lift · prog `0.150` | **`7/96 (7.3%)`** · **5/8 scenes** · 47 grasp / 23 lift · prog `0.522` | **0% → 7.3%** (`3.5×` prog) |

---

## 10. High-Res 1080p30 Pitch Video Pipeline (Skia Canvas2D + Gemini TTS + MuJoCo Composite)

To produce keynote-grade, high-resolution (`1920×1080` @ `30 fps`) pitch/explainer videos instead of static PIL slides + robotic `gTTS`, combine two internal Google3 skills:
- **`motion-pitch-studio`** (`google3/onlinesales/gpsell_products/agents/sso/motion_pitch_studio/SKILL.md`): zero-dependency HTML5 Skia Canvas2D + Headless Chrome → FFmpeg `image2pipe` streaming + EBU R128 loudness normalization.
- **`narrated-explainer-video`** (`google3/third_party/jetski/_agents/skills/narrated-explainer-video/SKILL.md`): audio-driven scene scheduling, Gemini TTS CLI, pure-function `renderAt(t)` animation, and visual spot-frame QA.

### End-to-End Recipe
1. **Render high-res MuJoCo simulation clips on the VM** (`--size 384 --fps 15`, producing `768×416` dual-camera MP4s from `trajectories.jsonl`, which holds native actions; `episodes.jsonl` from `collect_rollouts.py` omits actions):
   ```bash
   printf "N\n" | MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONPATH=~/projects/maxtext/src \
     /dev/shm/venvs/venv_libero/bin/python -m maxtext.rl_envs.libero.render_episode \
     --records /dev/shm/hengtaoguo/rollouts/<eval>/trajectories.jsonl \
     --out_dir /tmp/render_out --uids <uid> --size 384 --fps 15
   ```
2. **Generate studio-grade Gemini TTS narration** (one WAV per scene; write to `/tmp` then copy into scratch — the CLI refuses paths under `~/.gemini` and refuses to overwrite existing files, and `-output` must precede `tts`):
   ```bash
   rm -f /tmp/tts_work/01_hook.wav
   /google/bin/releases/gemini-agents-generate/generate \
     -output=/tmp/tts_work/01_hook.wav tts --voice=Charon "Your narration text..."
   ```
   - To hit a target duration (e.g. ~60s), tighten the script sentences rather than speeding up audio.
   - Mix WAVs at exact scene offsets and normalize with FFmpeg `loudnorm=I=-16:TP=-1.5:LRA=11`.
3. **Author a deterministic 1080p HTML5 Canvas2D stage (`stage.html`)**:
   - Expose `window.renderAt(ctx, schedule, totalS, t)` as a pure function of `t` driven by `schedule.json` (derived from actual WAV durations via `ffprobe`) so visuals never drift from audio.
   - Use dark studio slate (`#090D18`), subtle engineering grid, cubic-out easing, glowing animated flow pulses, live-drawing curves, and exact dark placeholder rectangles (e.g. `840×455` at `(80, 292)` and `(1000, 292)`) for video overlays.
4. **Stream 1080p30 frames from Headless Chrome → FFmpeg `image2pipe`** (zero Node.js / Playwright / temp PNGs):
   - Serve `stage.html` + `schedule.json` from a local Python `ThreadingMixIn` WSGI server on `127.0.0.1:0`.
   - Launch `/usr/bin/google-chrome --headless=new` with **critical corp flags**:
     `--user-data-dir=/tmp/chrome_pitch --no-proxy-server --proxy-bypass-list=* --disable-background-timer-throttling --disable-dev-shm-usage --window-size=1920,1080`
     *(without `--no-proxy-server --proxy-bypass-list=*`, corp PAC proxies stall localhost `fetch()` requests)*.
   - Batch `canvas.toBlob('image/jpeg', 0.95)` (24 frames/POST) into `ffmpeg -f image2pipe -vcodec mjpeg -framerate 30 -i pipe:0 -c:v libx264 -crf 16 -pix_fmt yuv420p base_motion.mp4`.
5. **Composite MuJoCo clips + normalized audio in one FFmpeg pass**:
   - Scale each sim clip with `fps=30,scale=840:455:flags=lanczos,tpad=stop_mode=clone:stop_duration=<dur+2>,trim=0:<dur>,setpts=PTS-STARTPTS+<t0>/TB` and `overlay=x:y:enable='between(t,t0,t1)':eof_action=pass`.
   - Encode final MP4 with `-c:v libx264 -preset slow -crf 17 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart`.
6. **Visual QA before delivery:** Extract 4–5 spot frames (`ffmpeg -ss <t> -i final.mp4 -frames:v 1 qa.png`), inspect them for label collisions/clipping, tweak `stage.html`, and re-render (~2 min).

### Reference Implementation
- Local artifact dir: `videos/rl_robotics_pitch_v2.mp4` (`67.7s`, `1920×1080` @ `30 fps`, `16.7 MB`), built by `scratch/pitch_v2/stage.html` + `scratch/pitch_v2/render_pitch_v2.py`.
