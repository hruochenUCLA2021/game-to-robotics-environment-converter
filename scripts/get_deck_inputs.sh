#!/usr/bin/env bash
# Fetch only two pinned upstream directories. Keep any existing worktrees intact.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p references/repos
fetch_deck_source() {
    local url="$1" name="$2" revision="$3" path="$4"
    local dest="references/repos/$name"
    if [[ -e "$dest" || -L "$dest" ]]; then
        if [[ -d "$dest/.git" && "$(git -C "$dest" rev-parse HEAD)" == "$revision" && -d "$dest/$path" ]]; then
            printf '%s\n' "Found $dest at the requested revision"
            return
        fi
        printf '%s\n' "Review the existing path $dest before fetching." >&2
        return 1
    fi
    local stage
    stage="$(mktemp -d "references/repos/.$name-XXXXXXXX")"
    git clone --depth=1 --filter=blob:none --no-checkout "$url" "$stage"
    git -C "$stage" sparse-checkout set --cone "$path"
    git -C "$stage" fetch --no-tags --depth=1 --filter=blob:none origin "$revision"
    git -C "$stage" checkout --detach "$revision"
    test "$(git -C "$stage" rev-parse HEAD)" = "$revision"
    test -d "$stage/$path"
    mv -T --no-clobber "$stage" "$dest"
    test ! -e "$stage"
}
fetch_deck_source https://github.com/google-deepmind/mujoco_menagerie.git mujoco_menagerie \
  0b8773ab17a2472e819ac366cd9f73d4df352435 unitree_go2
fetch_deck_source https://github.com/eppl-erau-db/go2_rl_ws.git go2_rl_ws \
  146a64d9cec414ead91775fe2d43c722edc7c649 src/unitree_ros2_python/share/models
