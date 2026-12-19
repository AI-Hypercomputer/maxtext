# Makefile for MaxText Lean 4 translation verification (Core + Execution Replay).
#
#   make selftest     # seconds, no Lean: gate, stage-machine, & replay stdlib tests
#   make demo         # ~30s, needs Lean 4.35.0: PASS + broken-copy MLP proofs
#   make test-lean    # ~30s, needs Lean 4.35.0: bit-exact float64/Rat Lean round-trip
#   make test-kernel  # needs JAX CPU (LTV_REPLAY_PYTHON): Pallas TPU interpret-mode replay
#
# Set LEAN=/path/to/lean-4.35.0/bin/lean if `lean` is not on PATH.

PYTHON ?= python3
LEAN ?=
LTV_REPLAY_PYTHON ?= $(PYTHON)

.PHONY: selftest inventory demo test-lean test-kernel

selftest:
	$(PYTHON) -m unittest discover -s tests -p "test_gates.py" -v
	$(PYTHON) -m unittest discover -s tests -p "test_kernel_replay.py" -v
	$(PYTHON) -m unittest discover -s tests -p "test_auto_config.py" -v
	$(PYTHON) -m unittest discover -s tests -p "test_inventory.py" -v

inventory:
	@test -n "$(CONFIG)" || (echo "usage: make inventory CONFIG=<model>/inventory_config.json OUT=<dir> [RUN_CONFIG=<file>]"; exit 2)
	$(PYTHON) tools/inventory.py --config $(CONFIG) --out $(OUT) $(if $(RUN_CONFIG),--write-config $(RUN_CONFIG),)

demo:
	LEAN="$(LEAN)" BUILD="$${BUILD:-/tmp/lean_verify_demo_build}" bash skill/templates/lean/build.sh

test-lean:
	LEAN="$(LEAN)" $(PYTHON) -m unittest discover -s tests -p "test_lean_roundtrip.py" -v

test-kernel:
	LTV_REPLAY_PYTHON="$(LTV_REPLAY_PYTHON)" $(PYTHON) -m unittest discover -s tests -p "test_kernel_replay.py" -v
