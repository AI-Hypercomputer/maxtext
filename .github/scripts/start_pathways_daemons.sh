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
# Launch the Pathways resource manager, worker, and proxy, then wait for the proxy
# to accept connections. Fails fast if any daemon exits during startup.
set -euo pipefail

# Return 1 (and report the exit status) if the daemon with this PID has exited.
check_daemon_alive() {
  local name="$1" pid="$2" status=0
  if kill -0 "${pid}" 2>/dev/null; then
    return 0
  fi
  wait "${pid}" || status=$?
  echo "ERROR: Pathways ${name} (pid ${pid}) exited with status ${status} during startup" >&2
  return 1
}

check_daemons_alive() {
  check_daemon_alive "Resource Manager" "${RM_PID}" &&
    check_daemon_alive "Worker" "${WORKER_PID}" &&
    check_daemon_alive "Proxy" "${PROXY_PID}"
}

wait_for_proxy() {
  echo "Waiting for Pathways Proxy at 127.0.0.1:29000..."
  local deadline=$((SECONDS + 60))
  while ((SECONDS < deadline)); do
    check_daemons_alive || return 1
    if python3 -c "import socket; socket.create_connection(('127.0.0.1', 29000), timeout=1)" 2>/dev/null; then
      echo "Pathways Proxy port is open and listening!"
      sleep 2  # Allow gRPC server to complete internal handshakes
      check_daemons_alive || return 1
      return 0
    fi
    sleep 2
  done
  echo "ERROR: Pathways Proxy failed to start within 60s" >&2
  return 1
}

dump_daemon_logs() {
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
}

# Omit --scratch_location / --gcs_scratch_location so Pathways uses its in-memory
# compilation cache instead of synchronous GCS cache RPCs on a cold per-run path.
echo "Starting Pathways Resource Manager..."
TPU_SKIP_MDS_QUERY=true /usr/pathways/run/cloud_pathways_server_sanitized \
  --server_port=29001 \
  --node_type=resource_manager \
  --enforce_kernel_ipv6_support=false \
  --instance_count=1 \
  --instance_type=tpuv6e:2x2 > /tmp/pathways_rm.log 2>&1 &
RM_PID=$!

echo "Starting Pathways Worker..."
/usr/pathways/run/cloud_pathways_server_sanitized \
  --server_port=29005 \
  --resource_manager_address=127.0.0.1:29001 \
  --enforce_kernel_ipv6_support=false > /tmp/pathways_worker.log 2>&1 &
WORKER_PID=$!

echo "Starting Pathways Proxy..."
XLA_FLAGS="--xla_dump_to=/tmp/aot_test_dump --xla_dump_hlo_as_text --xla_dump_hlo_module_re=jit_train_step" \
/usr/pathways/run/cloud_proxy_server_sanitized \
  --server_port=29000 \
  --resource_manager_address=127.0.0.1:29001 \
  --xla_tpu_scoped_vmem_limit_kib=65536 \
  --xla_tpu_spmd_rng_bit_generator_unsafe=true > /tmp/pathways_proxy.log 2>&1 &
PROXY_PID=$!

if ! wait_for_proxy; then
  dump_daemon_logs
  exit 1
fi
