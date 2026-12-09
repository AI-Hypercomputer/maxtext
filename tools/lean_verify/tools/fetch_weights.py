# pylint: disable=consider-using-f-string,missing-function-docstring,unused-variable
#!/usr/bin/env python3
"""Range-fetch selected tensors from a safetensors checkpoint on the Hugging Face Hub (or any HTTP server).

Downloads only the 8-byte header length, the JSON header, and the byte ranges of the tensors you ask for, and
writes them into a small local safetensors file. Useful to test one layer with real weights without
downloading a multi-hundred-GB checkpoint. Standard library only.

  fetch_weights.py --repo ORG/NAME --tensors 'model\\.layers\\.3\\.mlp\\..*' --out layer3_mlp.safetensors
  fetch_weights.py --repo ORG/NAME --revision main --list 'layers\\.3\\.'        # list matching tensors only
  fetch_weights.py --url https://host/path/model-00001-of-00002.safetensors --tensors '...' --out f.safetensors

For sharded checkpoints the tool reads model.safetensors.index.json and fetches from the right shards.
Gated repositories need a token in HF_TOKEN.
"""
import argparse
import json
import os
import re
import struct
import sys
import urllib.request


def _get(url, start=None, end=None):
  req = urllib.request.Request(url)
  tok = os.environ.get("HF_TOKEN")
  if tok and "huggingface.co" in url:
    req.add_header("Authorization", "Bearer " + tok)
  if start is not None:
    req.add_header("Range", "bytes=%d-%d" % (start, end))
  with urllib.request.urlopen(req, timeout=300) as r:
    return r.read()


def hub_url(repo, revision, filename):
  return "https://huggingface.co/%s/resolve/%s/%s" % (repo, revision, filename)


def header(url):
  n = struct.unpack("<Q", _get(url, 0, 7))[0]
  h = json.loads(_get(url, 8, 8 + n - 1))
  return 8 + n, h


def shards(args):
  if args.url:
    return {args.url: None}
  try:
    idx = json.loads(_get(hub_url(args.repo, args.revision, "model.safetensors.index.json")))
    files = sorted(set(idx["weight_map"].values()))
    return {hub_url(args.repo, args.revision, f): f for f in files}
  except Exception:  # pylint: disable=broad-except
    return {hub_url(args.repo, args.revision, "model.safetensors"): "model.safetensors"}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--repo")
  ap.add_argument("--revision", default="main")
  ap.add_argument("--url")
  ap.add_argument("--tensors", help="regex of tensor names to fetch")
  ap.add_argument("--list", help="regex: list matching tensor names, shapes and sizes; fetch nothing")
  ap.add_argument("--out")
  a = ap.parse_args()
  if not (a.repo or a.url):
    sys.exit("give --repo or --url")
  pat = re.compile(a.list or a.tensors or ".")
  picked = []
  for url, name in shards(a).items():
    base, h = header(url)
    for k, v in h.items():
      if k != "__metadata__" and pat.search(k):
        picked.append((k, v, url, base))
  if a.list or not a.out:
    total = 0
    for k, v, url, _ in sorted(picked):
      size = v["data_offsets"][1] - v["data_offsets"][0]
      total += size
      print("%-70s %-6s %-20s %10d" % (k, v["dtype"], v["shape"], size))
    print("%d tensors, %.1f MB" % (len(picked), total / 1e6))
    return
  meta, blobs, off = {}, [], 0
  for k, v, url, base in sorted(picked):
    s, e = v["data_offsets"]
    data = _get(url, base + s, base + e - 1) if e > s else b""
    meta[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + len(data)]}
    blobs.append(data)
    off += len(data)
    print("fetched %s %s %s" % (k, v["dtype"], v["shape"]))
  hdr = json.dumps(meta, separators=(",", ":")).encode()
  hdr += b" " * ((8 - len(hdr) % 8) % 8)
  with open(a.out, "wb") as f:
    f.write(struct.pack("<Q", len(hdr)))
    f.write(hdr)
    for b in blobs:
      f.write(b)
  print("wrote %s (%d tensors, %.1f MB)" % (a.out, len(meta), off / 1e6))


if __name__ == "__main__":
  main()
