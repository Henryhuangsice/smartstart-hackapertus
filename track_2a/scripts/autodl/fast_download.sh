#!/usr/bin/env bash
# Fast model download for mainland-China GPU clouds.
#   SOURCE=modelscope (default): the official swiss-ai/Apertus-v1.5-8B mirror on ModelScope —
#     same files (SHA256 of all six safetensors identical to Hugging Face), fast inside China,
#     no token needed.
#   SOURCE=hf-mirror: hf-mirror.com with aria2 (16 connections per file, resumable).
# huggingface_hub downloads each file over one connection; hf-mirror throttles single
# connections (measured on AutoDL: 9-14 MB/s, repeatedly dropping to 0). aria2 splits every
# file into parallel ranges and resumes after interruptions.
#
#   export HF_TOKEN=hf_...
#   bash scripts/autodl/fast_download.sh                     # -> /root/autodl-tmp/models/Apertus-v1.5-8B
#   MODEL=/root/autodl-tmp/models/Apertus-v1.5-8B STAGES="setup data train eval" bash scripts/autodl/run_all.sh
set -euo pipefail
REPO="${REPO:-swiss-ai/Apertus-v1.5-8B}"
DEST="${DEST:-/root/autodl-tmp/models/${REPO#*/}}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
mkdir -p "$DEST"
if [ "${SOURCE:-modelscope}" = modelscope ]; then
  python3 -m pip install -q "modelscope>=1.20"
  modelscope download --model "$REPO" --local_dir "$DEST" --exclude '*.pdf' 'assets/*' 'README.md'
else
: "${HF_TOKEN:?export HF_TOKEN=hf_... first}"
command -v aria2c >/dev/null || { apt-get update -qq && apt-get install -y -qq aria2 >/dev/null; }
mkdir -p "$DEST"

# file list of the repo (weights, configs, tokenizer, chat template)
HF_ENDPOINT="$HF_ENDPOINT" python3 - "$REPO" > "$DEST/.files" <<'EOF'
import os, sys
from huggingface_hub import list_repo_files
for f in list_repo_files(sys.argv[1], token=os.environ["HF_TOKEN"]):
    if f.endswith((".json", ".safetensors", ".jinja", ".txt", ".model")):
        print(f)
EOF
echo "$(wc -l < "$DEST/.files") files -> $DEST"
while read -r f; do
  printf '%s/%s/resolve/main/%s\n  out=%s\n' "$HF_ENDPOINT" "$REPO" "$f" "$f"
done < "$DEST/.files" > "$DEST/.aria2-input"

aria2c --input-file="$DEST/.aria2-input" --dir="$DEST" \
  --header="Authorization: Bearer $HF_TOKEN" \
  --max-concurrent-downloads=4 --split=16 --max-connection-per-server=16 --min-split-size=20M \
  --continue=true --auto-file-renaming=false --allow-overwrite=true \
  --max-tries=0 --retry-wait=5 --timeout=60 --summary-interval=30 --console-log-level=warn
fi

python3 - "$DEST" <<'EOF'
import json, os, sys
d = sys.argv[1]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
missing = sorted({f for f in idx["weight_map"].values() if not os.path.exists(os.path.join(d, f))})
assert not missing, f"missing shards: {missing}"
size = sum(os.path.getsize(os.path.join(d, f)) for f in set(idx["weight_map"].values()))
print(f"ok: all {len(set(idx['weight_map'].values()))} weight files present, {size / 1e9:.1f} GB in {d}")
EOF
