#!/usr/bin/env bash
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
#
# Stop leftover Pathways daemons, launch fresh ones, and wait for proxy readiness.
set -euo pipefail

stop_existing_daemons() {
  pkill -9 -f '/usr/pathways/run/cloud_pathways_server_sanitized' 2>/dev/null || true
  pkill -9 -f '/usr/pathways/run/cloud_proxy_server_sanitized' 2>/dev/null || true
  for _ in {1..10}; do
    if ! pgrep -f '/usr/pathways/run/cloud_(pathways|proxy)_server_sanitized' >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  echo "ERROR: Timed out waiting for stale Pathways daemons to exit" >&2
  return 1
}

wait_for_proxy() {
  echo "Waiting for Pathways Proxy at 127.0.0.1:29000..."
  for _ in {1..30}; do
    if python3 -c "import socket; socket.create_connection(('127.0.0.1', 29000), timeout=1)" 2>/dev/null; then
      echo "Pathways Proxy port is open and listening!"
      sleep 2  # Allow gRPC server to complete internal handshakes
      return 0
    fi
    sleep 2
  done
  echo "ERROR: Pathways Proxy failed to start within 60s" >&2
  for f in /tmp/pathways_rm.log /tmp/pathways_worker.log /tmp/pathways_proxy.log; do
    if [ -e "${f}" ]; then
      echo "=== ${f} ==="
      # This repository is public: drop internal build paths and hosts from daemon logs.
      sed \
        -e 's#/google/src/cloud/[^ ]*#[redacted-build-path]#g' \
        -e 's#[A-Za-z0-9_.-]*@[A-Za-z0-9_.-]*\.prod\.google\.com#[redacted-build-host]#g' \
        "${f}" || true
    fi
  done
  return 1
}

stop_existing_daemons

# Omit --scratch_location / --gcs_scratch_location so Pathways uses its in-memory
# compilation cache instead of synchronous GCS cache RPCs on a cold per-run path.
echo "Starting Pathways Resource Manager..."
TPU_SKIP_MDS_QUERY=true /usr/pathways/run/cloud_pathways_server_sanitized \
  --server_port=29001 \
  --node_type=resource_manager \
  --enforce_kernel_ipv6_support=false \
  --instance_count=1 \
  --instance_type=tpuv6e:2x2 > /tmp/pathways_rm.log 2>&1 &

echo "Starting Pathways Worker..."
/usr/pathways/run/cloud_pathways_server_sanitized \
  --server_port=29005 \
  --resource_manager_address=127.0.0.1:29001 \
  --enforce_kernel_ipv6_support=false > /tmp/pathways_worker.log 2>&1 &

echo "Starting Pathways Proxy..."
XLA_FLAGS="--xla_dump_to=/tmp/aot_test_dump --xla_dump_hlo_as_text --xla_dump_hlo_module_re=jit_train_step" \
/usr/pathways/run/cloud_proxy_server_sanitized \
  --server_port=29000 \
  --resource_manager_address=127.0.0.1:29001 \
  --xla_tpu_scoped_vmem_limit_kib=65536 \
  --xla_tpu_spmd_rng_bit_generator_unsafe=true > /tmp/pathways_proxy.log 2>&1 &

wait_for_proxy
