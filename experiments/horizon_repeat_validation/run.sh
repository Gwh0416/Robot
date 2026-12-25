#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/../.."
exec python -m experiments.horizon_repeat_validation.run "$@"
