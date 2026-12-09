# pylint: disable=consider-using-f-string,missing-function-docstring
#!/usr/bin/env python3
"""Permalinks for file:line citations, from a run's source pins.

  permalinks.py --run RUN --cite src/maxtext/models/qwen3.py:3320
  permalinks.py --run RUN --markdown IN.md [--out OUT.md]     # link every `path:line[-line]` citation

Links point to the pinned commit (https://github.com/<repo>/blob/<commit>/<path>#L<a>-L<b>), so they stay valid.
Only paths that match a pinned file are linked; everything else is left unchanged.
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
import ltv  # noqa: E402

CITE = re.compile(r"((?:[\w.-]+/)*[\w.-]+\.(?:py|yml|yaml|json|cc|h)):(\d+)(?:-L?(\d+))?")


def pins(run_cfg):
  return run_cfg["sources"]


def resolve(path, sources):
  hits = [s for s in sources if s["path"] == path or s["path"].endswith("/" + path)]
  return hits[0] if len(hits) == 1 else None


def permalink(src, a, b=None):
  repo = src["repo"]
  base = repo if "://" in repo else "https://github.com/" + repo
  frag = "#L%d" % a + ("-L%d" % b if b and b != a else "")
  return "%s/blob/%s/%s%s" % (base.rstrip("/"), src["commit"], src["path"], frag)


def link_citation(text, sources):
  m = CITE.fullmatch(text.strip())
  if not m:
    return None
  src = resolve(m.group(1), sources)
  if not src:
    return None
  return permalink(src, int(m.group(2)), int(m.group(3)) if m.group(3) else None)


def link_markdown(md, sources):
  """Replace `path:line` (in backticks or bare) by [path:line](permalink), outside fenced code blocks."""
  out, fenced = [], False
  for line in md.splitlines(keepends=True):
    if line.lstrip().startswith("```"):
      fenced = not fenced
      out.append(line)
      continue
    if fenced:
      out.append(line)
      continue

    def rep(m):
      src = resolve(m.group(1), sources)
      if not src:
        return m.group(0)
      label = m.group(0).strip("`")
      return "[%s](%s)" % (label, permalink(src, int(m.group(2)), int(m.group(3)) if m.group(3) else None))

    out.append(re.sub(r"`?" + CITE.pattern + r"`?", rep, line))
  return "".join(out)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run", required=True)
  ap.add_argument("--cite")
  ap.add_argument("--markdown")
  ap.add_argument("--out")
  a = ap.parse_args()
  sources = pins(ltv.Run(a.run).cfg)
  if a.cite:
    print(link_citation(a.cite, sources) or "no pinned file matches %s" % a.cite)
  if a.markdown:
    with open(a.markdown, encoding="utf-8") as mf:
      text = link_markdown(mf.read(), sources)
    if a.out:
      with open(a.out, "w", encoding="utf-8") as of:
        of.write(text)
    else:
      sys.stdout.write(text)


if __name__ == "__main__":
  main()
