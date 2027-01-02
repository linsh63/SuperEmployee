# Source explicitly in API/Worker terminals. No credentials are stored here.
export K3_BACKEND_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export K3_PYTHON=/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python
if [[ -z "${K3_DATA_DIR:-}" ]]; then
  if [[ -f "$K3_BACKEND_ROOT/.local/demo-trial-20261218/workspace/harness.sqlite3" ]]; then
    K3_DATA_DIR="$K3_BACKEND_ROOT/.local/demo-trial-20261218/workspace"
  else
    K3_DATA_DIR="$K3_BACKEND_ROOT/.local/k3-experience"
  fi
fi
export K3_DATA_DIR
export K3_FEISHU_ENABLED="${K3_FEISHU_ENABLED:-1}"
source /media/data10/linsih/clash/terminal-cn2/env.sh >/dev/null 2>&1
export PYTHONPATH="$K3_BACKEND_ROOT:$K3_BACKEND_ROOT/.local/rerank-perf/ort-cuda12:$K3_BACKEND_ROOT/.local/t2-interpretation-20261214/deps:$K3_BACKEND_ROOT/.local/retrieval-components-20261213/eval-deps:$K3_BACKEND_ROOT/.local/memory-upgrade-20261215/sdk-deps:/media/data2/linsih/compose_ref/harness/integrations/channels/oapi-sdk-python:$K3_BACKEND_ROOT/.local/feishu-sdk-runtime"
export LD_LIBRARY_PATH="$("$K3_PYTHON" -B - <<'PY'
from pathlib import Path
root=Path('/media/data10/linsih/miniconda3/envs/mars-infer/lib/python3.11/site-packages')
print(':'.join(str(path) for path in sorted(root.glob('nvidia/*/lib'))))
PY
)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${K3_GPU:-6}"
export HARNESS_EMBEDDING_PROVIDER=local HARNESS_RERANK_PROVIDER=local
export HARNESS_EMBEDDING_DEVICE=cuda HARNESS_RERANK_DEVICE=cuda
export HARNESS_EMBEDDING_CACHE=/media/data2/linsih/compose_ref/rag/m2-runtime/models
export HARNESS_RERANK_CACHE=/media/data2/linsih/compose_ref/rag/m2-runtime/models
export DEEPSEEK_BASE_URL=https://api.deepseek.com DEEPSEEK_MODEL=deepseek-flash
export HARNESS_OPERATING_MEMORY_AUTO_EXTRACT=1
export HARNESS_CHAT_MEMORY_CONTEXT=1
export HARNESS_GOVERNANCE_RAG=1
export HARNESS_BOT_AUTOMATION_ENABLED=1
export HARNESS_LIVE_DOC_AUTO_ENABLED=1
export HARNESS_AGENT_LOOP="${HARNESS_AGENT_LOOP:-1}"
export HARNESS_AGENT_SKILLS="${HARNESS_AGENT_SKILLS:-1}"
export HARNESS_AGENT_WRITE_TOOLS="${HARNESS_AGENT_WRITE_TOOLS:-1}"
