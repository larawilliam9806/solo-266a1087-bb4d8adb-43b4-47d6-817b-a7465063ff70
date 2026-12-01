#!/bin/sh
set -eu

# Seed local samples into the mounted volume when it is empty, so the web UI
# has selectable steps immediately. Real deployments can skip this by setting
# SEED_SAMPLES=0.
if [ "${SEED_SAMPLES:-1}" = "1" ] && [ ! -d "${CHECKPOINT_ROOT}/conversions" ]; then
    echo "[entrypoint] seeding sample checkpoints into ${CHECKPOINT_ROOT}"
    python -m scripts.seed_samples "${CHECKPOINT_ROOT}"
fi

exec gunicorn \
    --bind 0.0.0.0:8000 \
    --workers 1 \
    --threads 8 \
    --timeout 120 \
    --access-logfile - \
    'app.wsgi:app'
