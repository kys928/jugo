#!/usr/bin/env bash
set -euo pipefail
FILE_ID="15jKWYLTcb8VwE7XY_jcRvZTAmqy_ElJ_"
mkdir -p checkpoints
python - <<PY
import sys, subprocess
try:
    import gdown  # noqa
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
PY
gdown "https://drive.google.com/uc?id=${FILE_ID}" -O checkpoints.zip
unzip -o checkpoints.zip -d checkpoints
rm checkpoints.zip
echo "Doc2Graph checkpoints ready in ./checkpoints"
