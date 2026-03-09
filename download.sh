#!/usr/bin/env bash
set -euo pipefail

mkdir -p adapter_checkpoint


gdown --id 1Dvy0VY8n51cug25ZKgTTUwGv-KCaHHm6 -O adapter_checkpoint/adapter_model.safetensors
gdown --id 1mEhDb9w7upgsgi7R7PVtpoxsMcM26SFq -O adapter_checkpoint/adapter_config.json



ls -lh adapter_checkpoint
