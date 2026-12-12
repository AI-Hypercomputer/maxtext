#!/usr/bin/env bash
# Copyright 2023–2026 Google LLC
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

# Build and check all proofs in this directory, one file at a time (no lake needed).
#
#   ./build.sh                 # uses `lean` from PATH
#   LEAN=/path/to/lean ./build.sh
#
# Checks, in order:
#   1. every module in MODULES compiles (dependencies first);
#   2. no `sorry`, `admit`, `native_decide`, or user-declared `axiom` in any source file;
#   3. every `#print axioms` line lists only propext, Classical.choice, Quot.sound (or no axioms).
# Exit code 0 means all three hold.
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${LEAN:-}" ]; then
  if command -v lean >/dev/null 2>&1; then
    LEAN=lean
  else
    echo "Lean 4 not found. Put 'lean' on PATH or pass its path, e.g.:"
    echo "  LEAN=/path/to/lean-4.35.0-linux/bin/lean $0"
    echo "(Install: https://lean-lang.org/install/ or download a release from"
    echo " https://github.com/leanprover/lean4/releases and use bin/lean; no Mathlib or lake needed.)"
    exit 2
  fi
fi
if ! "$LEAN" --version >/dev/null 2>&1; then
  echo "Cannot run LEAN=$LEAN. Check the path (it should point to .../bin/lean)."; exit 2
fi
BUILD="${BUILD:-build}"
# Dependency order. Add your component files after Basic.
if [ -z "${MODULES:-}" ]; then
  # dependency order: foundations, shared vocabulary, per-side unit files, joint files, demo and catalogue
  MODULES="Verify/Basic Verify/Prims HF/Mlp MaxText/Mlp Joint/Mlp Verify/Component"
  [ -f Verify/BrokenCopies.lean ] && MODULES="$MODULES Verify/BrokenCopies"
fi
MODULES=($MODULES)

# Host hygiene: wait while the system file table is nearly full, and serialise builds on a shared lock if one
# is given (LTV_BUILD_LOCK=/path/to/lock); single-file Lean builds only.
lean_run() {
  local max="${LTV_FILE_NR_MAX:-600000}"
  while [ -r /proc/sys/fs/file-nr ] && [ "$(cut -f1 /proc/sys/fs/file-nr)" -ge "$max" ]; do
    echo "file-nr >= $max; waiting" >&2; sleep 15
  done
  if [ -n "${LTV_BUILD_LOCK:-}" ] && command -v flock >/dev/null 2>&1; then
    flock "$LTV_BUILD_LOCK" nice -n 19 env LEAN_NUM_THREADS="${LTV_LEAN_THREADS:-2}" "$LEAN" "$@"
  else
    nice -n 19 env LEAN_NUM_THREADS="${LTV_LEAN_THREADS:-2}" "$LEAN" "$@"
  fi
}

"$LEAN" --version
mkdir -p "$BUILD"
log="$BUILD/axioms.log"
: > "$log"

for m in "${MODULES[@]}"; do
  echo "== $m"
  mkdir -p "$BUILD/$(dirname "$m")"
  # Single-file compilation; LEAN_PATH lets later modules import earlier .olean files.
  if ! LEAN_PATH="$BUILD" lean_run -R . -o "$BUILD/$m.olean" "$m.lean" 2>&1 | tee -a "$log"; then
    echo "FAIL: $m does not compile"; exit 1
  fi
done

srcs=()
for m in "${MODULES[@]}"; do srcs+=("$m.lean"); done

# 2. Forbidden constructs (whole words, comments included: keep them out of comments too).
if grep -nwE 'sorry|admit|native_decide' "${srcs[@]}"; then
  echo "FAIL: sorry / admit / native_decide found"; exit 1
fi
if grep -nE '^[[:space:]]*(private[[:space:]]+)?axiom[[:space:]]' "${srcs[@]}"; then
  echo "FAIL: user-declared axiom found"; exit 1
fi

# 3. Axiom check on the #print axioms output.
bad=$(grep -E "depends on axioms" "$log" \
  | sed -E 's/.*depends on axioms: \[(.*)\]/\1/' | tr ',' '\n' | sed 's/^ *//; s/ *$//' \
  | grep -vxE 'propext|Classical\.choice|Quot\.sound' || true)
if [ -n "$bad" ]; then
  echo "FAIL: non-standard axioms:"; echo "$bad" | sort -u; exit 1
fi
n=$(grep -cE "depends on axioms|does not depend on any axioms" "$log" || true)
echo "OK: ${#MODULES[@]} modules compiled, no sorry, $n '#print axioms' results all standard"
