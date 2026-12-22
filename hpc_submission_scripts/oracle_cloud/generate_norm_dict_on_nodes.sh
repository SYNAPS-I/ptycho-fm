#!/usr/bin/env bash
set -euo pipefail

WORKDIR="${WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
SCRIPTS_DIR="${WORKDIR}/scripts"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the staged dataset directory on each node}"
NODELIST_FILE="${NODELIST_FILE:-}"
# Logging
LOG_DIR="${LOG_DIR:-$WORKDIR/workspace/logs}"
TMUX_SESSION_BASE="ptycho_normdict"
# Set to a positive integer to use only the first N nodes (0 = all nodes)
NUM_NODES=0

if [[ ! -d "${SCRIPTS_DIR}" ]]; then
  echo "ERROR: scripts dir not found: ${SCRIPTS_DIR}"
  exit 1
fi

if [[ -n "${NODELIST_FILE}" ]]; then
  if [[ ! -f "${NODELIST_FILE}" ]]; then
    echo "ERROR: NODELIST_FILE not found: ${NODELIST_FILE}"
    exit 1
  fi
  HOSTS="$(awk 'NF {print $1}' "${NODELIST_FILE}")"
else
  echo "Querying compute nodes via mgmt..."
  export NODES_JSON="$(mgmt nodes list --fields role=compute --format json)"

  HOSTS="$(python3 - <<'PY'
import json, os

raw = os.environ.get("NODES_JSON")
if not raw:
    raise RuntimeError("NODES_JSON is empty (mgmt query failed).")

data = json.loads(raw)
items = data.get("items") if isinstance(data, dict) else data
if not isinstance(items, list):
    raise RuntimeError(f"Unexpected NODES_JSON shape: {type(items).__name__}")

def get_hostname(n: dict):
    return n.get("hostname") or (n.get("fields") or {}).get("hostname")

def get_status(n: dict) -> str:
    return (n.get("status") or (n.get("fields") or {}).get("status") or "").lower()

preferred = []
for n in items:
    hn = get_hostname(n)
    if not hn:
        continue
    st = get_status(n)
    if st and st not in ("active", "ready", "running"):
        continue
    preferred.append(hn)

hosts = preferred or [hn for hn in (get_hostname(n) for n in items) if hn]
print("\n".join(hosts))
PY
<<< "${NODES_JSON}")"
fi

if [[ -z "${HOSTS}" ]]; then
  echo "ERROR: No hosts found"
  exit 1
fi

mapfile -t HOST_ARR <<< "${HOSTS}"
if [[ "${NUM_NODES}" -gt 0 ]]; then
  if [[ "${NUM_NODES}" -gt "${#HOST_ARR[@]}" ]]; then
    echo "ERROR: NUM_NODES (${NUM_NODES}) exceeds available hosts (${#HOST_ARR[@]})"
    exit 2
  fi
  HOST_ARR=("${HOST_ARR[@]:0:${NUM_NODES}}")
fi

mkdir -p "${LOG_DIR}"

printf "Hosts (%s):\n" "${#HOST_ARR[@]}"
printf '  - %s\n' "${HOST_ARR[@]}"

echo "Running normalization dict generation on all nodes..."

FAILURES=0
for host in "${HOST_ARR[@]}"; do
  log_file="${LOG_DIR}/make_normalization_dict_${host}.log"
  echo "  running on ${host}"
  session_name="${TMUX_SESSION_BASE}_${host}"
  printf -v job_command 'cd %q && source %q && torchrun --nnodes 1 --nproc_per_node 4 %q %q --output-path %q > %q 2>&1' \
    "$WORKDIR" "$WORKDIR/.venv/bin/activate" "$SCRIPTS_DIR/make_normalization_dict.py" \
    "$DATA_DIR" "${DATA_DIR%/}/normalization.pkl" "$log_file"
  printf -v tmux_command 'bash -lc %q' "$job_command"
  if ! ssh "${host}" "bash -s" <<EOF
set -euo pipefail
mkdir -p $(printf '%q' "$LOG_DIR")
if tmux has-session -t "${session_name}" >/dev/null 2>&1; then
  echo "ERROR: tmux session already exists: ${session_name}" >&2
  exit 10
fi
tmux new-session -d -s "${session_name}" $(printf '%q' "$tmux_command")
EOF
  then
    echo "  ERROR: failed on ${host} (see ${log_file})"
    FAILURES=$((FAILURES + 1))
  fi
  
done

if [[ "${FAILURES}" -gt 0 ]]; then
  echo "Done with failures: ${FAILURES}"
  exit 3
fi

echo "Done."
