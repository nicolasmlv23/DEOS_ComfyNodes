#!/bin/bash
# Idempotent setup for fresh RunComfy machines (apt/pip installs are lost on Cloud Save).
# Run from /workspace/ComfyUI:  bash custom_nodes/DEOS_ComfyNodes/setup_runcomfy.sh  then Restart ComfyUI.
pip install fast_simplification
apt-get update && apt-get install -y xvfb libgl1-mesa-dri libglx-mesa0 libegl1
F=custom_nodes/UltraTex-ComfyUI-nodes/core/render.py
if ! grep -q "backend='egl'" "$F"; then
  sed -i "s/create_standalone_context(require=330)/create_standalone_context(require=330, backend='egl')/" "$F"
fi
grep -n "create_standalone_context" "$F"
