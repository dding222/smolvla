#!/usr/bin/env bash
# Run the packaged base_drop checkpoint using the installed assignment environment.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"

# Support the course workspace layout and a copy placed on this PC's desktop.
if [[ -z "${RBY1_SIM_ROOT:-}" && -z "${RBY1_REPOS_ROOT:-}" && ! -d "$root/../rby1-sim-isaac" && -d "$HOME/package/RS/rby1-sim-isaac" ]]; then
    export RBY1_REPOS_ROOT="$HOME/package/RS"
fi

exec "$root/vla_lab/eval_smolvla.sh" \
    --policy-path "$root/pretrained_model" \
    --output "$root/results/$(date +%Y%m%d_%H%M%S)" \
    --n-action-steps 50 --smooth_3diff 10 \
    --vision-weight 1 --state-weight 1 "$@"
