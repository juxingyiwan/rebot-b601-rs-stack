#!/usr/bin/env bash
set -euo pipefail

# Apply, verify (--check), or revert (--revert) the pure B601-RS Cosmos Policy
# patch and overlay/ into $COSMOS_REPO (cloned at pinned commit 18a2acc).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

PATCH_FILE="$PKG_ROOT/patches/cosmos_policy_upstream_18a2acc.patch"
OVERLAY_DIR="$PKG_ROOT/overlay"
MANIFEST_FILE="$COSMOS_REPO/.b601_cosmos_overlay_manifest"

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

if [ ! -d "$COSMOS_REPO/.git" ]; then
  echo "ERROR: COSMOS_REPO is not a git checkout: $COSMOS_REPO" >&2
  echo "Clone $COSMOS_UPSTREAM_URL and checkout $COSMOS_UPSTREAM_COMMIT first." >&2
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
    if git -C "$COSMOS_REPO" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
      echo "[ok] upstream patch already applied"
    else
      git -C "$COSMOS_REPO" apply "$PATCH_FILE"
      echo "[ok] applied $(basename "$PATCH_FILE")"
    fi

    tmp_manifest="$(mktemp)"
    trap 'rm -f "$tmp_manifest"' EXIT
    copied=0
    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      mkdir -p "$COSMOS_REPO/$(dirname "$rel")"
      cp -f "$OVERLAY_DIR/$rel" "$COSMOS_REPO/$rel"
      echo "$rel" >> "$tmp_manifest"
      copied=$((copied + 1))
    done < <(collect_files "$OVERLAY_DIR")

    sort -u "$tmp_manifest" > "$MANIFEST_FILE"
    echo "[ok] installed $copied overlay file(s) -> $COSMOS_REPO"
    ;;

  check)
    status=0
    if git -C "$COSMOS_REPO" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
      echo "[ok] upstream patch is applied"
    else
      echo "[fail] upstream patch is NOT applied cleanly" >&2
      status=1
    fi

    checked=0
    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      if [ ! -f "$COSMOS_REPO/$rel" ] || ! cmp -s "$OVERLAY_DIR/$rel" "$COSMOS_REPO/$rel"; then
        echo "[fail] overlay mismatch: $rel" >&2
        status=1
      fi
      checked=$((checked + 1))
    done < <(collect_files "$OVERLAY_DIR")

    if [ "$status" -eq 0 ]; then
      echo "[ok] verified $checked overlay file(s) byte-for-byte"
    fi
    exit "$status"
    ;;

  revert)
    removed=0
    if [ -f "$MANIFEST_FILE" ]; then
      while IFS= read -r rel; do
        [ -z "$rel" ] && continue
        target="$COSMOS_REPO/$rel"
        if [ -f "$target" ]; then
          rm -f "$target"
          removed=$((removed + 1))
          dir="$(dirname "$target")"
          while [ "$dir" != "$COSMOS_REPO" ] && [ -d "$dir" ]; do
            rmdir "$dir" 2>/dev/null || break
            dir="$(dirname "$dir")"
          done
        fi
      done < "$MANIFEST_FILE"
      rm -f "$MANIFEST_FILE"
    fi
    echo "[ok] removed $removed overlay file(s)"

    if git -C "$COSMOS_REPO" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
      git -C "$COSMOS_REPO" apply --reverse "$PATCH_FILE"
      echo "[ok] reverted $(basename "$PATCH_FILE")"
    else
      echo "[skip] upstream patch is not currently applied"
    fi
    ;;
esac
