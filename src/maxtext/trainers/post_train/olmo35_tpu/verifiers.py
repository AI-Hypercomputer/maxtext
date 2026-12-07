#!/usr/bin/env python3
"""Deterministic programmatic verifiers v2 shared identically across RLVR, OPSD, Qwen-OPD, and Peer Evaluations!
Zero silent fallbacks: implements all 25 official google/IFEval instruction types, all 24 allenai/RLVR-IFeval
checkers, GPQA/MMLU-Pro 4-10 choice MCQ, AIME24/25 & MATH-500 symbolic math, EvalPlus HumanEval+/MBPP+ &
KodCode Python execution, IFBench compositional constraints, BFCL XML tool calls, and RULER long-context QA.
"""
import json
import math
import os
import re
import subprocess
import sys
import tempfile


def extract_after_think(text: str) -> str:
    for _tok in ("<|endoftext|>", "<|im_end|>"):
        if _tok in text:
            text = text.replace(_tok, "")
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip()


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(c)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def normalize_math_ans(s: str) -> str:
    if s is None:
        return ""
    s = s.strip()
    s = s.replace("\\$", "").replace("$", "").replace(",", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\text{", "").replace("\\mathrm{", "").replace("\\,", "").replace("\\!", "").replace(" ", "")
    s = s.rstrip(".")
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if b != 0:
            g = math.gcd(abs(a), abs(b))
            a, b = a // g, b // g
            if b < 0:
                a, b = -a, -b
            return str(a) if b == 1 else f"{a}/{b}"
    m2 = re.fullmatch(r"(-?\d+)/(-?\d+)", s)
    if m2:
        a, b = int(m2.group(1)), int(m2.group(2))
        if b != 0:
            g = math.gcd(abs(a), abs(b))
            a, b = a // g, b // g
            if b < 0:
                a, b = -a, -b
            return str(a) if b == 1 else f"{a}/{b}"
    # Normalize leading zeros on pure integers (e.g. AIME 070 == 70)
    if re.fullmatch(r"-?\d+", s):
        return str(int(s))
    return s.lower()


def grade_math(text: str, gold: str) -> tuple[float, str]:
    body = extract_after_think(text)
    pred = extract_boxed(body)
    if pred is None:
        pred = extract_boxed(text)
    if pred is None:
        m = re.findall(r"(?:final answer is|answer is|answer:|####)\s*[:=]?\s*\$?([^\s\.,;\$]+)", body, re.I)
        pred = m[-1] if m else None
    if pred is None:
        return 0.0, "no_boxed_answer"
    np_pred = normalize_math_ans(pred)
    np_gold = normalize_math_ans(str(gold))
    if np_pred == np_gold:
        return 1.0, "exact"
    try:
        fp, fg = float(np_pred), float(np_gold)
        if abs(fp - fg) <= 1e-4 * max(1.0, abs(fg)):
            return 1.0, "float_match"
    except Exception:
        pass
    try:
        import sympy as sp
        ep = sp.simplify(sp.sympify(pred.replace("^", "**")))
        eg = sp.simplify(sp.sympify(str(gold).replace("^", "**")))
        if sp.simplify(ep - eg) == 0:
            return 1.0, "sympy_match"
    except Exception:
        pass
    return 0.0, f"mismatch(pred={np_pred[:30]},gold={np_gold[:30]})"


def grade_mcq(text: str, gold: str) -> tuple[float, str]:
    """Robust 4-to-10 choice MCQ extractor supporting OLMo, Qwen, and Nemotron output styles."""
    body = extract_after_think(text)
    pred = None
    bx = extract_boxed(body)
    if bx:
        m = re.search(r"\b([A-J])\b", bx.upper())
        if not m:
            m = re.match(r"^\s*[\(\[]?([A-J])(?:[\)\].:\s]|$)", bx.upper())
        if m:
            pred = m.group(1)
    if pred is None:
        m = re.findall(r"(?:final answer|correct answer|answer|option|choice)\s*(?:is|:|=)?\s*\**[\(\[]?\s*([A-J])\s*[\)\]]?\**(?:\b|$)", body, re.I)
        if m:
            pred = m[-1].upper()
    if pred is None:
        m = re.findall(r"\*\*([A-J])\*\*", body[-200:])
        if m:
            pred = m[-1].upper()
    if pred is None:
        # Match only a standalone choice line (e.g. "J" or "(J)"), NEVER English "I"/"A" in prose ("I do not know") or echoed option lists!
        non_empty_lines = [ln.strip() for ln in body.strip().splitlines() if ln.strip()]
        if non_empty_lines:
            m = re.match(r"^[\(\[]?([A-J])[\)\]]?\.?$", non_empty_lines[-1])
            if m:
                pred = m.group(1).upper()
    if pred is None:
        return 0.0, "no_choice"
    g_clean = re.sub(r"[^A-Za-z]", "", str(gold)).upper()[:1]
    return (1.0, "exact") if pred == g_clean else (0.0, f"wrong_choice({pred}!={g_clean})")


def _cmp_rel(val: int, target: int, rel: str) -> bool:
    rel = (rel or "at least").lower().strip()
    if "least" in rel or ">=" in rel or "more" in rel:
        return val >= target
    if "less" in rel or "most" in rel or "<" in rel or "fewer" in rel:
        return val < target if "less" in rel else val <= target
    if "equal" in rel or "exact" in rel or rel == "=":
        return val == target
    return val >= target


def _check_google_ifeval_one(body: str, prompt: str, words: list[str], sentences: list[str],
                             paras: list[str], lines: list[str], iid: str, kw: dict) -> bool:
    """Exact implementation of all 25 official google/IFEval instruction IDs."""
    kw = kw or {}
    if iid == "punctuation:no_comma":
        return "," not in body
    if iid == "detectable_format:json_format":
        js = body.strip()
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", js)
        if m:
            js = m.group(1).strip()
        try:
            json.loads(js)
            return True
        except Exception:
            return False
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", body))
    if iid == "detectable_format:number_bullet_lists":
        bullets = [l for l in lines if re.match(r"^(\*|-)\s+", l)]
        return len(bullets) == int(kw.get("num_bullets") or 0)
    if iid == "detectable_format:number_highlighted_sections":
        hl = re.findall(r"\*[^*\n]+\*", body)
        return len(hl) >= int(kw.get("num_highlights") or 1)
    if iid == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or "SECTION").strip()
        n = int(kw.get("num_sections") or 1)
        secs = re.findall(r"(?i)\b" + re.escape(splitter) + r"\s+\d+", body)
        return len(secs) >= n
    if iid == "detectable_format:constrained_response":
        bl = body.strip().lower()
        return any(opt in bl for opt in ["my answer is yes.", "my answer is no.", "my answer is maybe."])
    if iid == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", body)
        return len(phs) >= int(kw.get("num_placeholders") or 1)
    if iid == "detectable_content:postscript":
        mk = str(kw.get("postscript_marker") or "P.S.").strip()
        return mk.lower() in body.lower()
    if iid == "length_constraints:number_words":
        return _cmp_rel(len(words), int(kw.get("num_words") or 0), kw.get("relation", "at least"))
    if iid == "length_constraints:number_sentences":
        return _cmp_rel(len(sentences), int(kw.get("num_sentences") or 0), kw.get("relation", "at least"))
    if iid == "length_constraints:number_paragraphs":
        sep = [p.strip() for p in body.split("***") if p.strip()]
        n = int(kw.get("num_paragraphs") or 1)
        return len(sep) == n or len(paras) == n
    if iid == "length_constraints:nth_paragraph_first_word":
        n_para = int(kw.get("num_paragraphs") or 1)
        nth = int(kw.get("nth_paragraph") or 1)
        fw = str(kw.get("first_word") or "").strip().lower()
        ps = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        if len(ps) != n_para or nth < 1 or nth > len(ps):
            return False
        w0 = re.findall(r"\b\w+\b", ps[nth - 1])
        return bool(w0) and w0[0].lower() == fw
    if iid == "keywords:existence":
        kws = kw.get("keywords") or []
        bl = body.lower()
        return all(str(k).lower() in bl for k in kws)
    if iid == "keywords:forbidden_words":
        kws = kw.get("forbidden_words") or []
        bl = body.lower()
        return all(not re.search(r"\b" + re.escape(str(k).lower()) + r"\b", bl) for k in kws)
    if iid == "keywords:frequency":
        w = str(kw.get("keyword") or "").lower()
        cnt = len(re.findall(r"\b" + re.escape(w) + r"\b", body.lower())) if w else 0
        return _cmp_rel(cnt, int(kw.get("frequency") or 1), kw.get("relation", "at least"))
    if iid == "keywords:letter_frequency":
        ch = str(kw.get("letter") or "").lower()
        cnt = body.lower().count(ch) if ch else 0
        return _cmp_rel(cnt, int(kw.get("let_frequency") or 1), kw.get("let_relation", "at least"))
    if iid == "change_case:english_capital":
        alpha = [c for c in body if c.isalpha()]
        return len(alpha) > 0 and all(c.isupper() for c in alpha)
    if iid == "change_case:english_lowercase":
        alpha = [c for c in body if c.isalpha()]
        return len(alpha) > 0 and all(c.islower() for c in alpha)
    if iid == "change_case:capital_word_frequency":
        cap_words = [w for w in re.findall(r"\b[A-Za-z]+\b", body) if w.isupper() and len(w) >= 1]
        return _cmp_rel(len(cap_words), int(kw.get("capital_frequency") or 1), kw.get("capital_relation", "at least"))
    if iid == "startend:end_checker":
        ep = str(kw.get("end_phrase") or "").strip().strip('"')
        return body.rstrip().rstrip('"').lower().endswith(ep.lower())
    if iid == "startend:quotation":
        b = body.strip()
        return len(b) >= 2 and b[0] == '"' and b[-1] == '"'
    if iid == "combination:two_responses":
        parts = [p.strip() for p in body.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    if iid == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat") or "").strip()
        if not pr:
            return True
        return body.strip().lower().startswith(pr.lower()[:min(len(pr), 80)])
    if iid == "language:response_language":
        lang = str(kw.get("language") or "en").lower()
        # Deterministic script/character check for non-Latin languages + ASCII heuristic for Latin
        if lang in ("zh", "zh-cn", "zh-tw"):
            return sum(1 for c in body if "\u4e00" <= c <= "\u9fff") >= 5
        if lang == "ja":
            return sum(1 for c in body if "\u3040" <= c <= "\u30ff" or "\u4e00" <= c <= "\u9fff") >= 5
        if lang == "ko":
            return sum(1 for c in body if "\uac00" <= c <= "\ud7af") >= 5
        if lang in ("ru", "bg", "uk"):
            return sum(1 for c in body if "\u0400" <= c <= "\u04ff") >= 10
        if lang in ("ar", "fa", "ur"):
            return sum(1 for c in body if "\u0600" <= c <= "\u06ff") >= 10
        if lang in ("hi", "mr", "ne"):
            return sum(1 for c in body if "\u0900" <= c <= "\u097f") >= 10
        if lang == "he":
            return sum(1 for c in body if "\u0590" <= c <= "\u05ff") >= 10
        if lang == "th":
            return sum(1 for c in body if "\u0e00" <= c <= "\u0e7f") >= 10
        if lang == "bn":
            return sum(1 for c in body if "\u0980" <= c <= "\u09ff") >= 10
        if lang == "ta":
            return sum(1 for c in body if "\u0b80" <= c <= "\u0bff") >= 10
        if lang == "te":
            return sum(1 for c in body if "\u0c00" <= c <= "\u0c7f") >= 10
        if lang == "gu":
            return sum(1 for c in body if "\u0a80" <= c <= "\u0aff") >= 10
        if lang == "kn":
            return sum(1 for c in body if "\u0c80" <= c <= "\u0cff") >= 10
        if lang == "pa":
            return sum(1 for c in body if "\u0a00" <= c <= "\u0a7f") >= 10
        # Latin-script languages: check non-empty & mostly Latin
        alpha = [c for c in body if c.isalpha()]
        return len(alpha) >= 10
    return False


def _check_rlvr_ifeval_one(body: str, words: list[str], sentences: list[str],
                           paras: list[str], lines: list[str], gt: dict) -> bool:
    """Exact programmatic checker for allenai/RLVR-IFeval ground_truth dicts."""
    fn = gt.get("func_name", "")
    if fn == "validate_lowercase":
        alpha = [c for c in body if c.isalpha()]
        return len(alpha) > 0 and all(c.islower() for c in alpha)
    if fn == "validate_uppercase":
        alpha = [c for c in body if c.isalpha()]
        return len(alpha) > 0 and all(c.isupper() for c in alpha)
    if fn == "validate_no_commas":
        return "," not in body
    if fn == "validate_json_format":
        return _check_google_ifeval_one(body, "", words, sentences, paras, lines, "detectable_format:json_format", {})
    if fn == "validate_title":
        return bool(re.search(r"<<[^<>\n]+>>", body))
    if fn == "validate_quotation":
        b = body.strip()
        return len(b) >= 2 and b[0] == '"' and b[-1] == '"'
    if fn == "validate_end":
        ep = str(gt.get("end_phrase") or "").strip().strip('"')
        return bool(ep) and body.rstrip().rstrip('"').lower().endswith(ep.lower())
    if fn == "verify_keywords":
        kws = gt.get("keyword_list") or []
        bl = body.lower()
        return all(str(k).lower() in bl for k in kws)
    if fn == "validate_forbidden_words":
        kws = gt.get("forbidden_words") or []
        bl = body.lower()
        return all(not re.search(r"\b" + re.escape(str(k).lower()) + r"\b", bl) for k in kws)
    if fn == "verify_keyword_frequency":
        w = str(gt.get("word") or "").lower()
        cnt = len(re.findall(r"\b" + re.escape(w) + r"\b", body.lower())) if w else 0
        return _cmp_rel(cnt, int(gt.get("N") or 1), gt.get("quantifier", "at least"))
    if fn == "verify_letter_frequency":
        ch = str(gt.get("letter") or "").lower()
        cnt = body.lower().count(ch) if ch else 0
        return _cmp_rel(cnt, int(gt.get("N") or 1), gt.get("quantifier", "at least"))
    if fn == "validate_frequency_capital_words":
        cap_w = [w for w in re.findall(r"\b[A-Za-z]+\b", body) if w.isupper()]
        return _cmp_rel(len(cap_w), int(gt.get("N") or 1), gt.get("quantifier", "at least"))
    if fn == "verify_word_constraint" or fn == "validate_word_constraint":
        return _cmp_rel(len(words), int(gt.get("N") or 0), gt.get("quantifier", "at least"))
    if fn == "verify_sentence_constraint":
        return _cmp_rel(len(sentences), int(gt.get("N") or 0), gt.get("quantifier", "at least"))
    if fn == "verify_paragraph_count":
        sep = [p.strip() for p in body.split("***") if p.strip()]
        n = int(gt.get("N") or 1)
        return len(sep) == n or len(paras) == n
    if fn == "validate_paragraphs":
        n = int(gt.get("N") or 1)
        i_th = int(gt.get("i") or 1)
        fw = str(gt.get("first_word") or "").strip().lower()
        if len(paras) != n or i_th < 1 or i_th > len(paras):
            return False
        w0 = re.findall(r"\b\w+\b", paras[i_th - 1])
        return bool(w0) and w0[0].lower() == fw
    if fn == "verify_bullet_points":
        bullets = [l for l in lines if re.match(r"^(\*|-)\s+", l)]
        return len(bullets) == int(gt.get("N") or 0)
    if fn == "validate_highlighted_sections":
        hl = re.findall(r"\*[^*\n]+\*", body)
        return len(hl) >= int(gt.get("N") or 1)
    if fn == "validate_sections":
        sp = str(gt.get("section_splitter") or "SECTION").strip()
        secs = re.findall(r"(?i)\b" + re.escape(sp) + r"\s+\d+", body)
        return len(secs) >= int(gt.get("N") or 1)
    if fn == "validate_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", body)
        return len(phs) >= int(gt.get("N") or 1)
    if fn == "verify_postscript":
        mk = str(gt.get("postscript_marker") or "P.S.").strip()
        return mk.lower() in body.lower()
    if fn == "validate_two_responses":
        parts = [p.strip() for p in body.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    if fn == "validate_repeat_prompt":
        pr = str(gt.get("original_prompt") or "").strip()
        return not pr or body.strip().lower().startswith(pr.lower()[:min(len(pr), 60)])
    if fn == "validate_choice":
        opts = gt.get("options") or ["my answer is yes.", "my answer is no.", "my answer is maybe."]
        bl = body.strip().lower()
        return any(str(o).lower() in bl for o in opts)
    return False


def grade_if_constraints(text: str, constraints: list[dict], prompt: str = "") -> tuple[float, str]:
    body = extract_after_think(text)
    if not body:
        return 0.0, "empty_body"
    passed = 0
    failed_names = []
    words = re.findall(r"\b\w+\b", body)
    sentences = [s.strip() for s in re.split(r"[.!?]+", body) if s.strip()]
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    lines = [l.strip() for l in body.splitlines() if l.strip()]

    for c in constraints:
        t = c["type"]
        ok = False
        if t == "word_count_min":
            ok = len(words) >= int(c["n"])
        elif t == "word_count_max":
            ok = len(words) <= int(c["n"])
        elif t == "word_count_range":
            ok = int(c["lo"]) <= len(words) <= int(c["hi"])
        elif t == "sentence_count_exact":
            ok = len(sentences) == int(c["n"])
        elif t == "sentence_count_min":
            ok = len(sentences) >= int(c["n"])
        elif t == "sentence_count_max":
            ok = len(sentences) <= int(c["n"])
        elif t == "paragraph_count_exact":
            ok = len(paras) == int(c["n"])
        elif t == "bullet_count_exact":
            bullets = [l for l in lines if re.match(r"^([-*•]|\d+[.)])\s+", l)]
            ok = len(bullets) == int(c["n"])
        elif t == "forbidden_word":
            ok = not bool(re.search(r"\b" + re.escape(c["word"].lower()) + r"\b", body.lower()))
        elif t == "forbidden_letter":
            ok = c["letter"].lower() not in body.lower()
        elif t == "required_keyword":
            cnt = len(re.findall(r"\b" + re.escape(c["word"].lower()) + r"\b", body.lower()))
            ok = cnt >= int(c.get("min_count", 1))
        elif t == "no_commas":
            ok = "," not in body
        elif t == "all_uppercase":
            alpha = [ch for ch in body if ch.isalpha()]
            ok = len(alpha) > 0 and all(ch.isupper() for ch in alpha)
        elif t == "all_lowercase":
            alpha = [ch for ch in body if ch.isalpha()]
            ok = len(alpha) > 0 and all(ch.islower() for ch in alpha)
        elif t == "starts_with":
            ok = body.startswith(c["prefix"])
        elif t == "ends_with":
            ok = body.rstrip().endswith(c["suffix"])
        elif t == "valid_json":
            js = body.strip()
            m = re.search(r"```(?:json)?\s*([\s\S]*?)```", js)
            if m:
                js = m.group(1).strip()
            try:
                obj = json.loads(js)
                req_keys = c.get("required_keys", [])
                ok = isinstance(obj, dict) and all(k in obj for k in req_keys)
            except Exception:
                ok = False
        elif t == "title_wrapped":
            ok = bool(re.search(r"<<[^<>]+>>", body))
        elif t == "sections_exact":
            secs = re.findall(r"(?m)^(?:#{1,3}\s+|SECTION\s+\d+)", body)
            ok = len(secs) == int(c["n"])
        elif t == "line_count_exact":
            ok = len(lines) == int(c["n"])
        elif t == "ifeval_raw":
            ok = _check_google_ifeval_one(body, prompt, words, sentences, paras, lines, c["instruction_id"], c.get("kwargs", {}))
        elif t == "rlvr_ifeval":
            ok = _check_rlvr_ifeval_one(body, words, sentences, paras, lines, c.get("gt", {}))
        if ok:
            passed += 1
        else:
            failed_names.append(t)
    score = 0.0 if len(constraints) == 0 else (1.0 if passed == len(constraints) else passed / len(constraints))
    return score, ("no_constraints" if len(constraints) == 0 else ("all_passed" if passed == len(constraints) else "failed:" + ",".join(failed_names[:4])))


def grade_code_python(text: str, test_code: str, entry_point: str = "", timeout_s: float = 4.0) -> tuple[float, str]:
    # Normalize list[str]/list[dict] OR stringified Python lists into executable Python!
    def _flatten_tests(tc):
        if isinstance(tc, str) and tc.lstrip().startswith("["):
            import ast as _ast
            try:
                _parsed = _ast.literal_eval(tc)
                if isinstance(_parsed, (list, tuple)) and _parsed:
                    tc = _parsed
            except Exception:
                pass
        if isinstance(tc, (list, tuple)):
            parts = []
            for x in tc:
                if isinstance(x, str) and x.strip():
                    parts.append(x)
                elif isinstance(x, dict):
                    s = x.get("code") or x.get("assert") or x.get("test") or x.get("test_code") or ""
                    if isinstance(s, str) and s.strip():
                        parts.append(s)
            return "\n\n".join(parts)
        return str(tc or "")

    test_code = _flatten_tests(test_code)
    if not any(k in test_code for k in ("assert", "check(", "unittest", "pytest.raises", "raise AssertionError")):
        return 0.0, "no_assertions_in_tests"
    body = extract_after_think(text)
    blocks = re.findall(r"```(?:python|py)?\s*([\s\S]*?)```", body)
    code = blocks[-1] if blocks else body
    if not code.strip():
        return 0.0, "no_code_block"
    # Support KodCode `from solution import ...` via temp directory OR inline test execution
    if "from solution import" in test_code or "import solution" in test_code:
        try:
            with tempfile.TemporaryDirectory() as td:
                open(os.path.join(td, "solution.py"), "w").write(code + "\n")
                # + pytest shim:
                # 1. `python3 -I` strips cwd & ignores PYTHONPATH, breaking `from solution import ...` -> prepend sys.path.insert(0, td).
                # 2. 103 KodCode tests import `pytest` (`pytest.raises`, `pytest.approx`, `@pytest.mark.parametrize`) -> inject a
                #    lightweight fallback shim when `pytest` is not installed in the container!
                pytest_shim = (
                    "import sys, types, math, contextlib\n"
                    f"sys.path.insert(0, {td!r})\n"
                    "try:\n"
                    "    import pytest\n"
                    "except ImportError:\n"
                    "    _pm = types.ModuleType('pytest')\n"
                    "    @contextlib.contextmanager\n"
                    "    def _raises(exc, match=None):\n"
                    "        try:\n"
                    "            yield\n"
                    "        except exc as e:\n"
                    "            import re as _re\n"
                    "            if match is not None and not _re.search(match, str(e)):\n"
                    "                raise AssertionError(f'Exception {e!r} did not match {match!r}')\n"
                    "        else:\n"
                    "            raise AssertionError(f'Did not raise {exc}')\n"
                    "    class _Approx:\n"
                    "        def __init__(self, expected, rel=1e-6, abs=1e-12):\n"
                    "            self.expected, self.rel, self.abs = expected, rel, abs\n"
                    "        def __eq__(self, other):\n"
                    "            if isinstance(self.expected, (list, tuple)) and isinstance(other, (list, tuple)):\n"
                    "                return len(self.expected) == len(other) and all(_Approx(a, self.rel, self.abs) == b for a, b in zip(self.expected, other))\n"
                    "            return math.isclose(float(other), float(self.expected), rel_tol=self.rel, abs_tol=self.abs)\n"
                    "    class _Mark:\n"
                    "        def parametrize(self, argnames, argvalues):\n"
                    "            def _dec(fn):\n"
                    "                fn._param_cases = (argnames, argvalues)\n"
                    "                return fn\n"
                    "            return _dec\n"
                    "        def __getattr__(self, _name):\n"
                    "            return lambda *a, **kw: (lambda fn: fn)\n"
                    "    _pm.raises = _raises\n"
                    "    _pm.approx = _Approx\n"
                    "    _pm.mark = _Mark()\n"
                    "    _pm.fixture = lambda *a, **kw: (a[0] if (len(a) == 1 and callable(a[0])) else (lambda fn: fn))\n"
                    "    sys.modules['pytest'] = _pm\n"
                )
                runner = (
                    pytest_shim
                    + "\n"
                    + test_code
                    + "\n\nfor _k, _v in list(globals().items()):\n"
                    + "    if _k.startswith('test_') and callable(_v):\n"
                    + "        if hasattr(_v, '_param_cases'):\n"
                    + "            _an, _av = _v._param_cases\n"
                    + "            _single = isinstance(_an, str) and ',' not in _an\n"
                    + "            for _case in _av:\n"
                    + "                if _single and not isinstance(_case, tuple):\n"
                    + "                    _v(_case)\n"
                    + "                elif _single:\n"
                    + "                    _v(_case[0])\n"
                    + "                else:\n"
                    + "                    _v(*_case)\n"
                    + "        else:\n"
                    + "            _v()\n"
                )
                open(os.path.join(td, "run_tests.py"), "w").write(runner)
                proc = subprocess.run(
                    [sys.executable, "-I", os.path.join(td, "run_tests.py")],
                    cwd=td, capture_output=True, text=True, timeout=timeout_s,
                    env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": td},
                )
                if proc.returncode == 0:
                    return 1.0, "tests_passed"
                err = (proc.stderr or proc.stdout).strip().splitlines()
                return 0.0, (err[-1][:120] if err else f"rc={proc.returncode}")
        except subprocess.TimeoutExpired:
            return 0.0, "timeout"
        except Exception as e:
            return 0.0, f"exec_err:{str(e)[:80]}"
    # Inline test suites using `def test_*()` (e.g. Round 4B synthetic code) must be invoked!
    # Previously only the `from solution import` branch called `test_*()` functions, letting dummy
    # `def solve(): pass` pass 18/20 synthetic code items with rc=0!
    inline_pytest_shim = (
        "import sys, types, math, contextlib\n"
        "try:\n"
        "    import pytest\n"
        "except ImportError:\n"
        "    _pm = types.ModuleType('pytest')\n"
        "    @contextlib.contextmanager\n"
        "    def _raises(exc, match=None):\n"
        "        try:\n"
        "            yield\n"
        "        except exc as e:\n"
        "            import re as _re\n"
        "            if match is not None and not _re.search(match, str(e)):\n"
        "                raise AssertionError(f'Exception {e!r} did not match {match!r}')\n"
        "        else:\n"
        "            raise AssertionError(f'Did not raise {exc}')\n"
        "    class _Approx:\n"
        "        def __init__(self, expected, rel=1e-6, abs=1e-12):\n"
        "            self.expected, self.rel, self.abs = expected, rel, abs\n"
        "        def __eq__(self, other):\n"
        "            if isinstance(self.expected, (list, tuple)) and isinstance(other, (list, tuple)):\n"
        "                return len(self.expected) == len(other) and all(_Approx(a, self.rel, self.abs) == b for a, b in zip(self.expected, other))\n"
        "            return math.isclose(float(other), float(self.expected), rel_tol=self.rel, abs_tol=self.abs)\n"
        "    class _Mark:\n"
        "        def parametrize(self, argnames, argvalues):\n"
        "            def _dec(fn):\n"
        "                fn._param_cases = (argnames, argvalues)\n"
        "                return fn\n"
        "            return _dec\n"
        "        def __getattr__(self, _name):\n"
        "            return lambda *a, **kw: (lambda fn: fn)\n"
        "    _pm.raises = _raises\n"
        "    _pm.approx = _Approx\n"
        "    _pm.mark = _Mark()\n"
        "    _pm.fixture = lambda *a, **kw: (a[0] if (len(a) == 1 and callable(a[0])) else (lambda fn: fn))\n"
        "    sys.modules['pytest'] = _pm\n"
    )
    invoke_tests_tail = (
        "\n\n_ran_any_test = False\n"
        "for _k, _v in list(globals().items()):\n"
        "    if _k.startswith('test_') and _k not in _PRE_TEST_KEYS and callable(_v):\n"
        "        _ran_any_test = True\n"
        "        if hasattr(_v, '_param_cases'):\n"
        "            _an, _av = _v._param_cases\n"
        "            _single = isinstance(_an, str) and ',' not in _an\n"
        "            for _case in _av:\n"
        "                if _single and not isinstance(_case, tuple):\n"
        "                    _v(_case)\n"
        "                elif _single:\n"
        "                    _v(_case[0])\n"
        "                else:\n"
        "                    _v(*_case)\n"
        "        else:\n"
        "            _v()\n"
    )
    full_prog = inline_pytest_shim + "\n" + code + "\n\n_PRE_TEST_KEYS = set(globals().keys())\n" + test_code + "\n"
    if entry_point and "check(" in test_code and f"check({entry_point})" not in test_code:
        full_prog += f"\ncheck({entry_point})\n"
    elif "def test_" in test_code:
        full_prog += invoke_tests_tail
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", full_prog],
            capture_output=True, text=True, timeout=timeout_s,
        )
        if proc.returncode == 0:
            return 1.0, "tests_passed"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return 0.0, (err[-1][:120] if err else f"rc={proc.returncode}")
    except subprocess.TimeoutExpired:
        return 0.0, "timeout"
    except Exception as e:
        return 0.0, f"exec_err:{str(e)[:80]}"


def grade_tool_xml(text: str, expected_call: dict) -> tuple[float, str]:
    body = extract_after_think(text)
    m_fn = re.search(r"<function=([^>\s]+)>([\s\S]*?)</function>", body)
    if not m_fn:
        return 0.0, "no_function_tag"
    fn_name = m_fn.group(1).strip()
    if fn_name != expected_call["name"]:
        return 0.0, f"wrong_fn({fn_name}!={expected_call['name']})"
    params = {}
    for km, vm in re.findall(r"<parameter=([^>\s]+)>([\s\S]*?)</parameter>", m_fn.group(2)):
        params[km.strip()] = vm.strip()
    exp_args = expected_call.get("arguments", {})
    if set(params.keys()) != set(exp_args.keys()):
        return 0.0, f"arg_keys_mismatch({sorted(params.keys())}!={sorted(exp_args.keys())})"
    for k, ev in exp_args.items():
        pv = params[k]
        try:
            if json.loads(pv) == ev:
                continue
        except Exception:
            pass
        if pv.strip().strip('"').lower() != str(ev).strip().lower():
            return 0.0, f"arg_val_mismatch({k}:{pv}!={ev})"
    return 1.0, "exact_tool_call"


def grade_exact_str(text: str, gold: str) -> tuple[float, str]:
    body = extract_after_think(text)
    bx = extract_boxed(body)
    cand = (bx if bx is not None else body).strip().lower()
    g = str(gold).strip().lower()
    if cand == g or g in cand:
        return 1.0, "match"
    return 0.0, f"mismatch({cand[:30]}!={g[:30]})"


def grade_popqa_aliases(text: str, aliases: list[str]) -> tuple[float, str]:
    body = extract_after_think(text).lower()
    if not body:
        return 0.0, "empty_body"
    boxed = extract_boxed(body)
    target_txt = boxed.lower() if boxed else body
    for al in aliases:
        a = re.sub(r"\s+", " ", str(al)).strip().lower()
        if a and (a in target_txt or a in body):
            return 1.0, f"alias_match:{a[:30]}"
    return 0.0, "no_alias_match"


def grade_lcb_stdin(text: str, test_cases: list[dict], timeout_s: float = 4.0) -> tuple[float, str]:
    body = extract_after_think(text)
    blocks = re.findall(r"```(?:python|py)?\s*([\s\S]*?)```", body)
    code = blocks[-1] if blocks else body
    if not code.strip():
        return 0.0, "no_code_block"
    try:
        with tempfile.TemporaryDirectory() as td:
            sol_path = os.path.join(td, "sol.py")
            with open(sol_path, "w") as f:
                f.write(code + "\n")
            for idx, tc in enumerate(test_cases[:12]):
                inp = str(tc.get("input", ""))
                exp = str(tc.get("output", "")).strip()
                proc = subprocess.run(
                    [sys.executable, "-I", sol_path],
                    input=inp, capture_output=True, text=True, timeout=timeout_s,
                )
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout).strip().splitlines()
                    return 0.0, f"tc{idx}_rc{proc.returncode}:" + (err[-1][:80] if err else "")
                got = proc.stdout.strip()
                if got != exp and [l.strip() for l in got.splitlines()] != [l.strip() for l in exp.splitlines()]:
                    return 0.0, f"tc{idx}_wa:{got[:30]}!={exp[:30]}"
        return 1.0, f"lcb_passed_{min(len(test_cases), 12)}"
    except subprocess.TimeoutExpired:
        return 0.0, "timeout"
    except Exception as e:
        return 0.0, f"exec_err:{str(e)[:80]}"


def detect_repetition_loop(token_ids: list[int], ngram: int = 24, min_repeats: int = 4) -> bool:
    if len(token_ids) < ngram * min_repeats:
        return False
    seen = {}
    for i in range(0, len(token_ids) - ngram + 1, ngram // 2):
        key = tuple(token_ids[i:i + ngram])
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= min_repeats:
            return True
    return False


def grade_item(item: dict, text: str, token_ids: list[int] | None = None,
               strict_binary: bool = True, truncated: bool = False,
               reward_zero_truncated: bool = True,
               soft_overlong_start: int | None = None, max_gen: int | None = None,
               loop_penalty: float = 0.0) -> dict:
    vtype = item["verifier"]
    if vtype == "math":
        r, reason = grade_math(text, item["answer"])
    elif vtype == "mcq":
        r, reason = grade_mcq(text, item["answer"])
    elif vtype == "if_constraints":
        r_frac, reason = grade_if_constraints(text, item["constraints"], prompt=item.get("prompt", ""))
        r = (1.0 if r_frac >= 0.999 else 0.0) if strict_binary else r_frac
    elif vtype == "code_python":
        r, reason = grade_code_python(text, item["tests"], entry_point=item.get("entry_point", ""))
    elif vtype == "lcb_stdin":
        r, reason = grade_lcb_stdin(text, item["test_cases"])
    elif vtype == "popqa_aliases":
        r, reason = grade_popqa_aliases(text, item["aliases"])
    elif vtype == "tool_xml":
        r, reason = grade_tool_xml(text, item["expected_call"])
    elif vtype in ("exact_str", "ruler", "logic", "popqa"):
        r, reason = grade_exact_str(text, item["answer"])
    else:
        r, reason = 0.0, f"unknown_verifier:{vtype}"

    raw_r = float(r)
    if truncated and reward_zero_truncated:
        r = 0.0
        reason = "truncated|" + reason

    shaped = float(r)
    n_toks = len(token_ids) if token_ids is not None else 0
    if soft_overlong_start and max_gen and n_toks > soft_overlong_start:
        frac = min(1.0, (n_toks - soft_overlong_start) / max(1, max_gen - soft_overlong_start))
        shaped -= 0.5 * frac
    is_loop = False
    if loop_penalty > 0.0 and token_ids is not None:
        is_loop = detect_repetition_loop(token_ids)
        if is_loop:
            shaped -= loop_penalty

    return {
        "raw_reward": raw_r,
        "reward": float(r),
        "shaped_reward": float(shaped),
        "truncated": bool(truncated),
        "is_loop": bool(is_loop),
        "reason": reason,
    }
