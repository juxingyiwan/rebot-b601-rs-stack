#!/usr/bin/env bash
set -euo pipefail

# Apply, verify (--check), or revert (--revert) the B601-RS uni-robot-agent patch,
# overlay/, and tests/ into $RUA_REPO (cloned at pinned commit 96c72ba).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

PATCH_FILE="$PKG_ROOT/patches/uni_robot_agent_96c72ba.patch"
OVERLAY_DIR="$PKG_ROOT/overlay"
TESTS_DIR="$PKG_ROOT/tests"
MANIFEST_FILE="$RUA_REPO/.b601_rua_overlay_manifest"

MODE="apply"
case "${1:-}" in
  "") MODE="apply" ;;
  --check) MODE="check" ;;
  --revert) MODE="revert" ;;
  -h|--help)
    echo "Usage: bash scripts/install_overlay.sh [--check|--revert]"
    exit 0
    ;;
  *)
    echo "Unknown argument: $1" >&2
    echo "Usage: bash scripts/install_overlay.sh [--check|--revert]" >&2
    exit 2
    ;;
esac

if [ ! -d "$RUA_REPO/.git" ]; then
  echo "ERROR: RUA_REPO is not a git checkout: $RUA_REPO" >&2
  echo "Clone $RUA_UPSTREAM_URL and checkout $RUA_UPSTREAM_COMMIT first." >&2
  exit 1
fi

if [ ! -f "$PATCH_FILE" ]; then
  echo "ERROR: Missing patch file: $PATCH_FILE" >&2
  exit 1
fi

collect_files() {
  local base="$1"
  if [ -d "$base" ]; then
    (cd "$base" && find . -type f ! -name '.gitkeep' ! -name '*.pyc' ! -path '*/__pycache__/*' | sed 's|^\./||' | sort)
  fi
}

case "$MODE" in
  apply)
    if git -C "$RUA_REPO" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
      echo "[ok] upstream patch already applied"
    else
      git -C "$RUA_REPO" apply "$PATCH_FILE"
      echo "[ok] applied $(basename "$PATCH_FILE")"
    fi

    tmp_manifest="$(mktemp)"
    trap 'rm -f "$tmp_manifest"' EXIT
    copied=0
    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      mkdir -p "$RUA_REPO/$(dirname "$rel")"
      cp -f "$OVERLAY_DIR/$rel" "$RUA_REPO/$rel"
      echo "$rel" >> "$tmp_manifest"
      copied=$((copied + 1))
    done < <(collect_files "$OVERLAY_DIR")

    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      mkdir -p "$RUA_REPO/tests/$(dirname "$rel")"
      cp -f "$TESTS_DIR/$rel" "$RUA_REPO/tests/$rel"
      echo "tests/$rel" >> "$tmp_manifest"
      copied=$((copied + 1))
    done < <(collect_files "$TESTS_DIR")

    sort -u "$tmp_manifest" > "$MANIFEST_FILE"
    echo "[ok] installed $copied overlay/test file(s) -> $RUA_REPO"
    ;;

  check)
    status=0
    if git -C "$RUA_REPO" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
      echo "[ok] upstream patch is applied"
    else
      echo "[fail] upstream patch is NOT applied cleanly" >&2
      status=1
    fi

    checked=0
    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      if [ ! -f "$RUA_REPO/$rel" ] || ! cmp -s "$OVERLAY_DIR/$rel" "$RUA_REPO/$rel"; then
        echo "[fail] overlay mismatch: $rel" >&2
        status=1
      fi
      checked=$((checked + 1))
    done < <(collect_files "$OVERLAY_DIR")

    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      if [ ! -f "$RUA_REPO/tests/$rel" ] || ! cmp -s "$TESTS_DIR/$rel" "$RUA_REPO/tests/$rel"; then
        echo "[fail] test mismatch: tests/$rel" >&2
        status=1
      fi
      checked=$((checked + 1))
    done < <(collect_files "$TESTS_DIR")

    if [ "$status" -eq 0 ]; then
      echo "[ok] verified $checked overlay/test file(s) byte-for-byte"
    fi
    exit "$status"
    ;;

  revert)
    removed=0
    if [ -f "$MANIFEST_FILE" ]; then
      while IFS= read -r rel; do
        [ -z "$rel" ] && continue
        target="$RUA_REPO/$rel"
        if [ -f "$target" ]; then
          rm -f "$target"
          removed=$((removed + 1))
          dir="$(dirname "$target")"
          while [ "$dir" != "$RUA_REPO" ] && [ -d "$dir" ]; do
            rmdir "$dir" 2>/dev/null || break
            dir="$(dirname "$dir")"
          done
        fi
      done < "$MANIFEST_FILE"
      rm -f "$MANIFEST_FILE"
    fi
    echo "[ok] removed $removed overlay/test file(s)"

    if git -C "$RUA_REPO" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
      git -C "$RUA_REPO" apply --reverse "$PATCH_FILE"
      echo "[ok] reverted $(basename "$PATCH_FILE")"
    else
      echo "[skip] upstream patch is not currently applied"
    fi
    ;;
esac
