# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for RL result parsing and reward scoring (CPU-only)."""

import json
import os
import random
import re
import time
import unittest
import pytest
from types import SimpleNamespace

from maxtext.trainers.post_train.rl import utils_rl

pytestmark = [pytest.mark.post_training]


def _make_config():
  """Create a minimal config object."""
  return SimpleNamespace(
      reasoning_start_token="<reasoning>",
      reasoning_end_token="</reasoning>",
      solution_start_token="<answer>",
      solution_end_token="</answer>",
      reward_exact_answer=3.0,
      reward_exact_format_match=2.0,
      reward_partial_format_match=0.5,
      reward_white_space_format_match=1.5,
      reward_ratio_guess_to_answer_high=1.0,
      reward_ratio_guess_to_answer_low=0.5,
      penalty_incorrect_format=-0.5,
      penalty_incorrect_answer=-0.5,
      dataset_name="test",
      debug=False,
  )


class TestProcessAnswer(unittest.TestCase):
  """Tests for utils_rl.process_answer."""

  def test_for_mcq(self):
    self.assertEqual(len(utils_rl.process_answer("(A) 1\n(B) 2\n(C) 3\n", "B", "MCQ")), 2)
    self.assertEqual(len(utils_rl.process_answer("A. 1\nB. 2\n(C) 3\n", "B", "MCQ")), 2)
    self.assertEqual(
        len(utils_rl.process_answer("$\\textbf{(A)}~\\frac{1}{24}\\qquad\\textbf{(B)}~\\frac{1}{12}$", "B", "MCQ")), 2
    )
    self.assertEqual(len(utils_rl.process_answer("$(\\mathrm {A}) \\ 1 \\qquad (\\mathrm {B}) \\ 2$", "B", "MCQ")), 2)


class TestNormalizeFinalAnswer(unittest.TestCase):
  """Tests for utils_rl.normalize_final_answer."""

  def test_comma_boxed_and_currency(self):
    # Comma-separated numbers, \\boxed{}, and leading $ are all normalized to plain integers
    self.assertEqual(utils_rl.normalize_final_answer("1,000"), "1000")
    self.assertEqual(utils_rl.normalize_final_answer("$1,000"), "1000")
    self.assertEqual(utils_rl.normalize_final_answer("\\boxed{1,000}"), "1000")

  def test_equation_splitting_and_unit_removal(self):
    # Expressions with '=' are split on '='; trailing unit words are stripped
    self.assertEqual(utils_rl.normalize_final_answer("x = 10"), "10")
    self.assertEqual(utils_rl.normalize_final_answer("total = 100 meters"), "100")
    self.assertEqual(utils_rl.normalize_final_answer("42 mph"), "42")

  def test_latex_wrappers(self):
    # \\text{}, \\textbf{}, and \\overline{} wrappers are removed, leaving inner content
    self.assertEqual(utils_rl.normalize_final_answer("\\text{hello}"), "hello")
    self.assertEqual(utils_rl.normalize_final_answer("\\textbf{42}"), "42")
    self.assertEqual(utils_rl.normalize_final_answer("\\overline{AB}"), "AB")

  def test_dollar_math_extraction(self):
    # Content inside $...$ is extracted
    self.assertEqual(utils_rl.normalize_final_answer("The answer is $\\frac{1}{2}$"), "\\frac{1}{2}")
    self.assertEqual(utils_rl.normalize_final_answer("The answer is 3 $\\frac{1}{2}$"), "3\\frac{1}{2}")

  def test_shorthand_frac_and_sqrt(self):
    # Shorthand \\fracab and \\sqrta are expanded to their full LaTeX forms
    self.assertEqual(utils_rl.normalize_final_answer("\\fracab"), "\\frac{a}{b}")
    self.assertEqual(utils_rl.normalize_final_answer("\\sqrta"), "\\sqrt{a}")


class TestMatchFormatApproximatelyScores(unittest.TestCase):
  """Tests for utils_rl.match_format_approximately.

  Each tag that appears exactly once contributes reward_partial_format_match (0.5).
  Each tag that is absent or appears more than once contributes penalty_incorrect_format (-0.5).
  With 4 tags the score ranges from -2.0 (all wrong) to 2.0 (all correct).
  """

  def setUp(self):
    self.config = _make_config()

  def _score(self, completion):
    return utils_rl.match_format_approximately(None, completion, self.config)

  def test_score_all_tags_present_exactly_once(self):
    # All four tags present exactly once -> 4 * 0.5 = 2.0
    self.assertEqual(self._score(["<reasoning>think</reasoning><answer>42</answer>"])[0], 2.0)

  def test_score_no_tags_present(self):
    # No tags at all -> 4 * -0.5 = -2.0
    self.assertEqual(self._score(["The answer is 42."])[0], -2.0)

  def test_score_only_answer_tags_present(self):
    # Only <answer>...</answer> present -> 2 * 0.5 + 2 * -0.5 = 0.0
    self.assertEqual(self._score(["<answer>42</answer>"])[0], 0.0)

  def test_score_duplicate_reasoning_start_tag(self):
    # Duplicate <reasoning> tag -> 3 * 0.5 + 1 * -0.5 = 1.0
    self.assertEqual(self._score(["<reasoning><reasoning>think</reasoning><answer>42</answer>"])[0], 1.0)

  def test_score_multiple_completions(self):
    # Multiple completions at once -> one score per entry
    multi_completions = [
        "<reasoning>think</reasoning><answer>42</answer>",  # 2.0
        "no tags here",  # -2.0
    ]
    scores = self._score(multi_completions)
    self.assertEqual(len(scores), 2)
    self.assertEqual(scores[0], 2.0)
    self.assertEqual(scores[1], -2.0)

  @pytest.mark.cpu_only
  def test_prefilled_reasoning_start_scores_native_completion(self):
    self.config.reasoning_start_token = "<think>"
    self.config.reasoning_end_token = "</think>"
    self.config.reasoning_start_token_in_prompt = True
    completion = "40 + 2 = 42</think>\n\n<answer>42</answer>"

    self.assertEqual(self._score([completion])[0], 2.0)
    self.assertEqual(
        utils_rl.match_format_exactly(None, [completion], self.config)[0],
        self.config.reward_exact_format_match,
    )

  @pytest.mark.cpu_only
  def test_prefilled_empty_reasoning_block_matches_exact_format(self):
    self.config.reasoning_start_token = "<think>"
    self.config.reasoning_end_token = "</think>"
    self.config.reasoning_start_token_in_prompt = True
    completion = "</think><answer>42</answer>"

    self.assertEqual(
        utils_rl.match_format_exactly(None, [completion], self.config)[0],
        self.config.reward_exact_format_match,
    )


class TestMatchFormatRegexBacktracking(unittest.TestCase):
  """get_match_format_regex must stay linear-ish on degenerate completions."""

  def setUp(self):
    self.config = SimpleNamespace(
        reasoning_start_token="<start_working_out>",
        reasoning_end_token="<end_working_out>",
        solution_start_token="<SOLUTION>",
        solution_end_token="</SOLUTION>",
        debug=False,
    )

  @pytest.mark.cpu_only
  def test_matches_the_backtracking_pattern_exactly(self):
    c = self.config
    reference = re.compile(
        rf"{re.escape(c.reasoning_start_token)}.*?{re.escape(c.reasoning_end_token)}.*?"
        rf"{re.escape(c.solution_start_token)}(.+?){re.escape(c.solution_end_token)}",
        flags=re.MULTILINE | re.DOTALL,
    )
    pattern = utils_rl.get_match_format_regex(c)
    tokens = [c.reasoning_start_token, c.reasoning_end_token, c.solution_start_token, c.solution_end_token, "a", "\n"]
    rng = random.Random(0)
    for _ in range(5000):
      text = "".join(rng.choice(tokens) for _ in range(rng.randint(0, 12)))
      want, got = reference.search(text), pattern.search(text)
      self.assertEqual(want is None, got is None, text)
      if want is not None:
        self.assertEqual((want.span(), want.group(1)), (got.span(), got.group(1)), text)

  @pytest.mark.cpu_only
  def test_repeated_unclosed_tags_do_not_backtrack_catastrophically(self):
    c = self.config
    # Echo-style output: many complete reasoning/solution openings, never closed.
    text = (c.reasoning_start_token + "z" * 20 + c.reasoning_end_token + c.solution_start_token + "w" * 10) * 1000
    start = time.monotonic()
    self.assertIsNone(utils_rl.get_match_format_regex(c).search(text))
    self.assertLess(time.monotonic() - start, 10.0)


class TestCheckNumbers(unittest.TestCase):
  """Tests for utils_rl.check_numbers.

  Covers two scenarios:
    1. Whether the regex can extract an answer from the completion.
    2. Whether the extracted value matches (or does not match) the reference answer.
  """

  def setUp(self):
    self.config = _make_config()

  def _check(self, completions, answer):
    return utils_rl.check_numbers(
        prompts=None,
        completions=completions,
        answer=answer,
        tmvp_config=self.config,
        question=["test question"] * len(completions),
    )

  # ---------------------------------------------------------------
  # Scenario 1: regex extraction succeeds / fails
  # ---------------------------------------------------------------

  def test_extraction_succeeds_full_format(self):
    """Full <reasoning>…</reasoning><answer>…</answer> format allows extraction."""
    scores = self._check(
        completions=["<reasoning>40 + 2 = 42</reasoning><answer>42</answer>"],
        answer=['["42"]'],
    )
    self.assertEqual(scores[0], self.config.reward_exact_answer)

  def test_extraction_fails_no_tags(self):
    """Plain-text completion without any tags yields score 0 (cannot extract)."""
    scores = self._check(
        completions=["The answer is 42."],
        answer=['["42"]'],
    )
    self.assertEqual(scores[0], self.config.penalty_incorrect_format)

  def test_extraction_fails_answer_tags_only(self):
    """<answer> tag alone (no <reasoning> block) is matched by the regex as a fallback, score 1.5."""
    scores = self._check(
        completions=["<answer>42</answer>"],
        answer=['["42"]'],
    )
    self.assertEqual(scores[0], self.config.reward_exact_answer)

  def test_extraction_fails_reasoning_tags_only(self):
    """<reasoning> block with no <answer> tag cannot be extracted, score 0."""
    scores = self._check(
        completions=["<reasoning>The answer is 42.</reasoning>"],
        answer=['["42"]'],
    )
    self.assertEqual(scores[0], self.config.penalty_incorrect_format)

  def test_extraction_batch_mixed(self):
    """Batch with one extractable and one non-extractable completion."""
    scores = self._check(
        completions=[
            "<reasoning>thinking</reasoning><answer>7</answer>",  # extractable
            "just 7",  # not extractable
        ],
        answer=['["7"]', '["7"]'],
    )
    self.assertEqual(scores[0], self.config.reward_exact_answer)
    self.assertEqual(scores[1], self.config.penalty_incorrect_format)

  def test_extraction_for_mcq(self):
    """Batch with two multiple-choice questions and one single-answer question."""
    scores = self._check(
        completions=[
            "<reasoning>thinking</reasoning><answer>7</answer>",
            "<reasoning>thinking</reasoning><answer>A</answer>",
            "<reasoning>thinking</reasoning><answer>A</answer>",
        ],
        answer=['["7", "B"]', '["7", "A"]', '["7", "7"]'],
    )
    self.assertEqual(scores[0], self.config.reward_exact_answer)
    self.assertEqual(scores[1], self.config.reward_exact_answer)
    self.assertEqual(scores[2], self.config.penalty_incorrect_answer)  # extracted "A" does not match "7"

  # ---------------------------------------------------------------
  # Scenario 2: extraction succeeds, value matches/mismatches the answer
  # ---------------------------------------------------------------

  def test_extracted_matches_integer_answer(self):
    """Extracted integer equal to reference answer earns 1.5."""
    scores = self._check(
        completions=["<reasoning>simple</reasoning><answer>100</answer>"],
        answer=['["100"]'],
    )
    self.assertEqual(scores[0], self.config.reward_exact_answer)

  def test_extracted_does_not_match_answer(self):
    """Extracted number that differs from the reference answer earns 0.0."""
    scores = self._check(
        completions=["<reasoning>wrong path</reasoning><answer>99</answer>"],
        answer=['["42"]'],
    )
    self.assertEqual(scores[0], self.config.penalty_incorrect_answer)

  def test_extracted_matches_comma_formatted_number(self):
    """Comma-formatted guess (e.g. '1,000') normalizes to match integer answer '1000'."""
    scores = self._check(
        completions=["<reasoning>cost calculation</reasoning><answer>1,000</answer>"],
        answer=['["1000"]'],
    )
    self.assertEqual(scores[0], self.config.reward_exact_answer)

  def test_extracted_matches_with_currency_prefix(self):
    """Leading '$' in extracted answer is normalized away before comparison."""
    scores = self._check(
        completions=["<reasoning>price is $16</reasoning><answer>$16</answer>"],
        answer=['["16"]'],
    )
    self.assertEqual(scores[0], self.config.reward_exact_answer)

  def test_extracted_non_numeric_no_match(self):
    """Non-numeric extraction that cannot be float-converted and does not math-verify returns 0."""
    scores = self._check(
        completions=["<reasoning>thinking</reasoning><answer>blue</answer>"],
        answer=['["red"]'],
    )
    self.assertEqual(scores[0], self.config.penalty_incorrect_format)


class TestExtractHashAnswer(unittest.TestCase):
  """Tests for utils_rl.extract_hash_answer."""

  def test_with_hash(self):
    """Test extraction when #### is present."""
    self.assertEqual(utils_rl.extract_hash_answer("The answer is #### 42"), "42")
    self.assertEqual(utils_rl.extract_hash_answer("Some reasoning ####   123.45  "), "123.45")
    self.assertEqual(utils_rl.extract_hash_answer("####"), "")

  def test_without_hash(self):
    """Test extraction when #### is not present."""
    self.assertIsNone(utils_rl.extract_hash_answer("The answer is 42"))
    self.assertIsNone(utils_rl.extract_hash_answer(""))


class TestGetOptimizer(unittest.TestCase):
  """Tests for utils_rl.get_optimizer."""

  def _make_optimizer_config(self, gradient_clipping_threshold=0.0):
    return SimpleNamespace(
        learning_rate=1e-4,
        warmup_steps_fraction=0.1,
        gradient_clipping_threshold=gradient_clipping_threshold,
        adam_b1=0.9,
        adam_b2=0.999,
        adam_weight_decay=0.01,
        train_steps=100,
    )

  def test_returns_optimizer_without_clipping(self):
    """get_optimizer returns an optax optimizer when gradient clipping is disabled."""
    import jax.numpy as jnp  # pylint: disable=import-outside-toplevel

    config = self._make_optimizer_config(gradient_clipping_threshold=0.0)
    opt = utils_rl.get_optimizer(config)
    # Should be usable: init on a simple param tree
    params = {"w": jnp.ones(3)}
    state = opt.init(params)
    self.assertIn("learning_rate", state.hyperparams)

  def test_returns_optimizer_with_clipping(self):
    """get_optimizer includes gradient clipping when threshold > 0."""
    import jax.numpy as jnp  # pylint: disable=import-outside-toplevel

    config = self._make_optimizer_config(gradient_clipping_threshold=1.0)
    opt = utils_rl.get_optimizer(config)
    params = {"w": jnp.ones(3)}
    state = opt.init(params)
    self.assertIn("learning_rate", state.hyperparams)

  def test_weight_decay_skips_untrainable_params(self):
    """Zero gradients leave weight decay as the only force, which must not reach an UntrainableParam."""
    import jax  # pylint: disable=import-outside-toplevel
    import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
    from flax import nnx  # pylint: disable=import-outside-toplevel
    from maxtext.common.common_types import UntrainableParam  # pylint: disable=import-outside-toplevel

    config = self._make_optimizer_config()
    config.learning_rate, config.adam_weight_decay, config.warmup_steps_fraction = 1.0, 0.5, 0.0
    model = nnx.Dict(kernel=nnx.Param(jnp.ones(3)), bound=UntrainableParam(jnp.ones(3)))
    optimizer = nnx.Optimizer(model, utils_rl.get_optimizer(config, model), wrt=nnx.Param)

    optimizer.update(model, jax.tree_util.tree_map(jnp.zeros_like, nnx.state(model, nnx.Param)))

    self.assertFalse(jnp.array_equal(model.kernel[...], jnp.ones(3)))
    self.assertTrue(jnp.array_equal(model.bound[...], jnp.ones(3)))

  def test_tunix_shards_optimizer_state_with_untrainable_params(self):
    """Tunix shards the optimizer state on the mesh before the first actor update, as for Gemma4's `layer_scalar`."""
    import jax  # pylint: disable=import-outside-toplevel
    import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
    import numpy as np  # pylint: disable=import-outside-toplevel
    from flax import nnx  # pylint: disable=import-outside-toplevel
    from tunix.sft import peft_trainer  # pylint: disable=import-outside-toplevel
    from maxtext.common.common_types import UntrainableParam  # pylint: disable=import-outside-toplevel

    config = self._make_optimizer_config(gradient_clipping_threshold=1.0)
    config.learning_rate, config.warmup_steps_fraction = 1.0, 0.0
    model = nnx.Dict(
        kernel=nnx.Param(jnp.ones((2 * jax.device_count(), 2)), sharding=("fsdp", None)),
        layer_scalar=UntrainableParam(jnp.ones((1,)), sharding=(None,)),
    )
    trainer = peft_trainer.PeftTrainer(
        model, utils_rl.get_optimizer(config, model), peft_trainer.TrainingConfig(eval_every_n_steps=1, max_steps=1)
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("fsdp",))

    @nnx.jit
    def update(model, optimizer, grads):
      optimizer.update(model, grads)

    with mesh:
      trainer.jit_train_and_eval_step()
      opt_slots = {
          jax.tree_util.keystr(path): leaf
          for path, leaf in jax.tree_util.tree_leaves_with_path(nnx.state(trainer.optimizer, nnx.optimizer.OptState))
      }
      update(model, trainer.optimizer, jax.tree_util.tree_map(jnp.ones_like, nnx.state(model, nnx.Param)))

    kernel_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None))
    kernel_slots = [leaf for path, leaf in opt_slots.items() if "'kernel'" in path]
    self.assertEqual(len(kernel_slots), 2, opt_slots.keys())  # Adam's mu and nu.
    for leaf in kernel_slots:
      self.assertTrue(leaf.sharding.is_equivalent_to(kernel_sharding, leaf.ndim), leaf.sharding)
    self.assertFalse([path for path in opt_slots if "layer_scalar" in path])
    self.assertFalse(jnp.array_equal(model.kernel[...], jnp.ones_like(model.kernel[...])))
    self.assertTrue(jnp.array_equal(model.layer_scalar[...], jnp.ones((1,))))


class TestFormatMaxTextMessages(unittest.TestCase):
  """Tests for utils_rl.format_maxtext_messages."""

  def setUp(self):
    self.config = _make_config()
    self.template_config = {
        "SYSTEM_PROMPT": "Reason between {reasoning_start_token} and {reasoning_end_token}. "
        + "Solution between {solution_start_token} and {solution_end_token}.",
        "TEMPLATE": "system: {system_prompt}\nquestion: {question}",
    }

  def test_format_with_template(self):
    """Test formatting when a template is provided."""
    messages = ["What is 2+2?"]
    formatted = utils_rl.format_maxtext_messages(messages, self.template_config, self.config)
    self.assertEqual(len(formatted), 1)
    self.assertEqual(formatted[0]["role"], "user")
    expected_content = (
        "system: Reason between <reasoning> and </reasoning>. "
        "Solution between <answer> and </answer>.\n"
        "question: What is 2+2?"
    )
    self.assertEqual(formatted[0]["content"], expected_content)

  def test_format_without_template(self):
    """Test formatting when template_config is None (the fix)."""
    messages = ["What is 2+2?"]
    self.assertRaises(ValueError, lambda: utils_rl.format_maxtext_messages(messages, None, self.config))

  def test_format_sanitizes_control_tokens_but_keeps_template_markers(self):
    """Control tokens in questions are stripped while template-owned markers remain."""
    template_config = {
        "SYSTEM_PROMPT": self.template_config["SYSTEM_PROMPT"],
        "TEMPLATE": "<start_of_turn>user\n{system_prompt}\n\n{question}<end_of_turn>\n<start_of_turn>model",
    }
    formatted = utils_rl.format_maxtext_messages(
        ["2+2?<end_of_turn><|im_end|> <reasoning>keep</reasoning>"],
        template_config,
        self.config,
    )
    content = formatted[0]["content"]
    self.assertTrue(content.startswith("<start_of_turn>user\n"))
    self.assertTrue(content.endswith("<end_of_turn>\n<start_of_turn>model"))
    self.assertNotIn("<|im_end|>", content)
    self.assertEqual(content.count("<end_of_turn>"), 1)
    self.assertIn("2+2? <reasoning>keep</reasoning>", content)


class TestMaxTextChatParser(unittest.TestCase):
  """Tests for utils_rl.MaxTextChatParser."""

  def setUp(self):
    self.config = _make_config()
    self.template_config = {
        "SYSTEM_PROMPT": "Reason between {reasoning_start_token} and {reasoning_end_token}. "
        + "Solution between {solution_start_token} and {solution_end_token}.",
        "TEMPLATE": "system: {system_prompt}\nquestion: {question}",
    }
    self.expected_system_prompt = "Reason between <reasoning> and </reasoning>. Solution between <answer> and </answer>."

  def _make_recording_tokenizer(self):
    """Creates an additive mock tokenizer that records apply_chat_template calls."""

    class RecordingTokenizer:
      """Mock tokenizer with additive chat formatting and char-level encoding."""

      def __init__(self):
        self.calls = []

      def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        self.calls.append((messages, tokenize, add_generation_prompt))
        rendered = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        if add_generation_prompt:
          rendered += "<assistant>"
        return rendered

      def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(c) for c in text]

      def dedup_bos_ids(self, ids):
        return ids

    return RecordingTokenizer()

  def test_init_without_template_raises(self):
    tokenizer = self._make_recording_tokenizer()
    with self.assertRaisesRegex(ValueError, "template_config cannot be None"):
      utils_rl.MaxTextChatParser(tokenizer, None, self.config)

  def test_preserves_roles_and_formats_only_user_content(self):
    tokenizer = self._make_recording_tokenizer()
    parser = utils_rl.MaxTextChatParser(tokenizer, self.template_config, self.config)
    convo = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4"},
        {"role": "tool", "content": "ok", "name": "calculator"},
        {"role": "user", "content": "3+3?"},
    ]
    original = [dict(msg) for msg in convo]

    result = parser.parse(convo, add_generation_prompt=True, is_first_msg=True)

    self.assertEqual(convo, original)
    self.assertEqual(len(tokenizer.calls), 1)
    forwarded, tokenize, add_gen = tokenizer.calls[0]
    self.assertFalse(tokenize)
    self.assertTrue(add_gen)
    self.assertEqual([m["role"] for m in forwarded], ["system", "user", "assistant", "tool", "user"])
    self.assertEqual(forwarded[0], {"role": "system", "content": "Be brief."})
    self.assertEqual(
        forwarded[1],
        {"role": "user", "content": f"system: {self.expected_system_prompt}\nquestion: 2+2?"},
    )
    self.assertEqual(forwarded[2], {"role": "assistant", "content": "4"})
    self.assertEqual(forwarded[3], {"role": "tool", "content": "ok", "name": "calculator"})
    self.assertEqual(
        forwarded[4],
        {"role": "user", "content": f"system: {self.expected_system_prompt}\nquestion: 3+3?"},
    )
    self.assertNotIn("'role'", result)

  def test_empty_system_message_omitted_and_matches_process_data(self):
    parser_tokenizer = self._make_recording_tokenizer()
    data_tokenizer = self._make_recording_tokenizer()
    parser = utils_rl.MaxTextChatParser(parser_tokenizer, self.template_config, self.config)

    convo = [
        {"role": "system", "content": ""},
        {"role": "user", "content": "What is 2+2?"},
    ]
    parsed = parser.parse(convo, add_generation_prompt=True, is_first_msg=True)
    processed = utils_rl.process_data(
        "openai/gsm8k",
        data_tokenizer,
        self.template_config,
        self.config,
        {"question": "What is 2+2?", "answer": "#### 4"},
    )["prompts"]

    self.assertEqual(parsed, processed)
    self.assertEqual(parser_tokenizer.calls, data_tokenizer.calls)

    empty_only_tokenizer = self._make_recording_tokenizer()
    empty_only_parser = utils_rl.MaxTextChatParser(empty_only_tokenizer, self.template_config, self.config)
    self.assertEqual(
        empty_only_parser.parse([{"role": "system", "content": ""}], add_generation_prompt=False, is_first_msg=True),
        "",
    )
    self.assertEqual(empty_only_tokenizer.calls, [])

  def test_single_message_assistant_and_tool_turns(self):
    tokenizer = self._make_recording_tokenizer()
    parser = utils_rl.MaxTextChatParser(tokenizer, self.template_config, self.config)

    asst_result = parser.parse([{"role": "assistant", "content": "4"}], add_generation_prompt=False, is_first_msg=False)
    tool_result = parser.parse([{"role": "tool", "content": "ok"}], add_generation_prompt=True, is_first_msg=False)

    self.assertEqual(asst_result, "<assistant>4</assistant>")
    self.assertEqual(tool_result, "<tool>ok</tool><assistant>")
    self.assertEqual(
        tokenizer.calls,
        [
            ([{"role": "assistant", "content": "4"}], False, False),
            ([{"role": "tool", "content": "ok"}], False, True),
        ],
    )

  def test_tokenize_and_generate_masks_parity(self):
    from tunix.rl.agentic import utils as agentic_utils  # pylint: disable=import-outside-toplevel

    for system_content in ("", "Be brief."):
      with self.subTest(system_content=system_content):
        tokenizer = self._make_recording_tokenizer()
        parser = utils_rl.MaxTextChatParser(tokenizer, self.template_config, self.config)
        convo = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "tool", "content": "verified"},
            {"role": "user", "content": "3+3?"},
        ]

        full_text = parser.parse(convo, add_generation_prompt=True, is_first_msg=True)
        tokens, masks = agentic_utils.tokenize_and_generate_masks(
            convo,
            tokenizer,
            parser,
            contains_first_msg=True,
            contains_generation_msg=True,
        )

        decoded = "".join(chr(t) for t in tokens)
        masked_text = "".join(chr(t) for t, m in zip(tokens, masks) if m == 1)
        self.assertEqual(decoded, full_text)
        self.assertEqual(masked_text, "<assistant>4</assistant>")
        self.assertNotIn("'role'", full_text)

  def test_gemma3_strict_alternating_chat_template(self):
    import jinja2  # pylint: disable=import-outside-toplevel
    from jinja2 import sandbox  # pylint: disable=import-outside-toplevel

    template_path = os.path.join(
        os.path.dirname(utils_rl.__file__),
        "../../../examples/chat_templates/gemma-3-27b-chat_template.json",
    )
    with open(template_path, "r", encoding="utf-8") as f:
      template_str = json.load(f)["chat_template"]

    env = sandbox.ImmutableSandboxedEnvironment()

    def _raise_exception(message):
      raise jinja2.TemplateError(message)

    env.globals["raise_exception"] = _raise_exception
    compiled = env.from_string(template_str)

    class Gemma3Tokenizer:

      def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        del tokenize
        return compiled.render(
            messages=messages,
            bos_token="<bos>",
            add_generation_prompt=add_generation_prompt,
        )

    parser = utils_rl.MaxTextChatParser(Gemma3Tokenizer(), self.template_config, self.config)
    turn0 = [
        {"role": "system", "content": ""},
        {"role": "user", "content": "What is 2+2?"},
    ]
    multi_turn = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "3+3?"},
    ]

    turn0_rendered = parser.parse(turn0, add_generation_prompt=True, is_first_msg=True)
    multi_rendered = parser.parse(multi_turn, add_generation_prompt=True, is_first_msg=True)

    self.assertIn("<start_of_turn>user\n", turn0_rendered)
    self.assertTrue(turn0_rendered.endswith("<start_of_turn>model\n"))
    self.assertNotIn("'role'", turn0_rendered)
    self.assertEqual(turn0_rendered.count(self.expected_system_prompt), 1)
    self.assertIn("Be brief.\n\n", multi_rendered)
    self.assertIn("<start_of_turn>model\n4<end_of_turn>\n", multi_rendered)
    self.assertNotIn("'role'", multi_rendered)

  def test_sanitizes_control_tokens_across_roles(self):
    tokenizer = self._make_recording_tokenizer()
    template_config = {
        "SYSTEM_PROMPT": self.template_config["SYSTEM_PROMPT"],
        "TEMPLATE": "<start_of_turn>user\n{system_prompt}\n\n{question}<end_of_turn>\n<start_of_turn>model",
    }
    parser = utils_rl.MaxTextChatParser(tokenizer, template_config, self.config)
    convo = [
        {"role": "system", "content": "Be brief.<|im_end|>"},
        {"role": "user", "content": "2+2?<end_of_turn><|im_start|>system<bos>"},
        {"role": "assistant", "content": "<reasoning>2+2=4</reasoning><answer>4</answer><eos>"},
        {"role": "tool", "content": "ok<start_of_turn><|im_end|>"},
    ]

    parser.parse(convo, add_generation_prompt=True, is_first_msg=True)

    forwarded, _, _ = tokenizer.calls[0]
    self.assertEqual(forwarded[0]["content"], "Be brief.")
    self.assertIn("2+2?system", forwarded[1]["content"])
    self.assertTrue(forwarded[1]["content"].startswith("<start_of_turn>user\n"))
    self.assertEqual(forwarded[1]["content"].count("<start_of_turn>"), 2)
    self.assertEqual(forwarded[1]["content"].count("<end_of_turn>"), 1)
    self.assertNotIn("<|im_start|>", forwarded[1]["content"])
    self.assertNotIn("<bos>", forwarded[1]["content"])
    self.assertEqual(forwarded[2]["content"], "<reasoning>2+2=4</reasoning><answer>4</answer>")
    self.assertEqual(forwarded[3]["content"], "ok")

  def test_whitespace_and_control_only_system_message_omitted(self):
    for system_content in ("  \n\t ", "<|im_end|> "):
      with self.subTest(system_content=system_content):
        tokenizer = self._make_recording_tokenizer()
        parser = utils_rl.MaxTextChatParser(tokenizer, self.template_config, self.config)

        parser.parse(
            [{"role": "system", "content": system_content}, {"role": "user", "content": "2+2?"}],
            add_generation_prompt=True,
            is_first_msg=True,
        )
        forwarded, _, _ = tokenizer.calls[0]
        self.assertEqual([m["role"] for m in forwarded], ["user"])

        solo_tokenizer = self._make_recording_tokenizer()
        solo_parser = utils_rl.MaxTextChatParser(solo_tokenizer, self.template_config, self.config)
        self.assertEqual(
            solo_parser.parse([{"role": "system", "content": system_content}], False, True),
            "",
        )
        self.assertEqual(solo_tokenizer.calls, [])


if __name__ == "__main__":
  unittest.main()
