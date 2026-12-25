#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/../../.."
exec "${ROBOT_PYTHON:-python}" -B -m experiments.action_chunk_verifier.focused.run "$@"
