#!/usr/bin/env bash
set -euo pipefail

# Apply, verify (--check), or revert (--revert) the B601-RS Evo-RLT patch,
# overlay/, and tests/ into $EVO_RLT_REPO (cloned at pinned commit 43ae17a).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

PATCH_FILE="$PKG_ROOT/patches/evo_rlt_upstream_43ae17a.patch"
OVERLAY_DIR="$PKG_ROOT/overlay"
TESTS_DIR="$PKG_ROOT/tests"
MANIFEST_FILE="$EVO_RLT_REPO/.b601_evo_rlt_overlay_manifest"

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

if [ ! -d "$EVO_RLT_REPO/.git" ]; then
  echo "ERROR: EVO_RLT_REPO is not a git checkout: $EVO_RLT_REPO" >&2
  echo "Clone $EVO_RLT_UPSTREAM_URL and checkout $EVO_RLT_UPSTREAM_COMMIT first." >&2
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
    if git -C "$EVO_RLT_REPO" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
      echo "[ok] upstream patch already applied"
    else
      git -C "$EVO_RLT_REPO" apply "$PATCH_FILE"
      echo "[ok] applied $(basename "$PATCH_FILE")"
    fi

    tmp_manifest="$(mktemp)"
    trap 'rm -f "$tmp_manifest"' EXIT
    copied=0
    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      mkdir -p "$EVO_RLT_REPO/$(dirname "$rel")"
      cp -f "$OVERLAY_DIR/$rel" "$EVO_RLT_REPO/$rel"
      echo "$rel" >> "$tmp_manifest"
      copied=$((copied + 1))
    done < <(collect_files "$OVERLAY_DIR")

    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      mkdir -p "$EVO_RLT_REPO/tests/$(dirname "$rel")"
      cp -f "$TESTS_DIR/$rel" "$EVO_RLT_REPO/tests/$rel"
      echo "tests/$rel" >> "$tmp_manifest"
      copied=$((copied + 1))
    done < <(collect_files "$TESTS_DIR")

    LIMITS_SRC="$PKG_ROOT/configs/rebot_driver_limits.json"
    LIMITS_REL="configs/hardware/rebot_driver_limits.json"
    if [ -f "$LIMITS_SRC" ]; then
      mkdir -p "$EVO_RLT_REPO/$(dirname "$LIMITS_REL")"
      cp -f "$LIMITS_SRC" "$EVO_RLT_REPO/$LIMITS_REL"
      echo "$LIMITS_REL" >> "$tmp_manifest"
      copied=$((copied + 1))
    fi

    sort -u "$tmp_manifest" > "$MANIFEST_FILE"
    echo "[ok] installed $copied overlay/test/config file(s) -> $EVO_RLT_REPO"
    ;;

  check)
    status=0
    if git -C "$EVO_RLT_REPO" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
      echo "[ok] upstream patch is applied"
    else
      echo "[fail] upstream patch is NOT applied cleanly" >&2
      status=1
    fi

    checked=0
    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      if [ ! -f "$EVO_RLT_REPO/$rel" ] || ! cmp -s "$OVERLAY_DIR/$rel" "$EVO_RLT_REPO/$rel"; then
        echo "[fail] overlay mismatch: $rel" >&2
        status=1
      fi
      checked=$((checked + 1))
    done < <(collect_files "$OVERLAY_DIR")

    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      if [ ! -f "$EVO_RLT_REPO/tests/$rel" ] || ! cmp -s "$TESTS_DIR/$rel" "$EVO_RLT_REPO/tests/$rel"; then
        echo "[fail] test mismatch: tests/$rel" >&2
        status=1
      fi
      checked=$((checked + 1))
    done < <(collect_files "$TESTS_DIR")

    LIMITS_SRC="$PKG_ROOT/configs/rebot_driver_limits.json"
    LIMITS_REL="configs/hardware/rebot_driver_limits.json"
    if [ -f "$LIMITS_SRC" ]; then
      if [ ! -f "$EVO_RLT_REPO/$LIMITS_REL" ] || ! cmp -s "$LIMITS_SRC" "$EVO_RLT_REPO/$LIMITS_REL"; then
        echo "[fail] config mismatch: $LIMITS_REL" >&2
        status=1
      fi
      checked=$((checked + 1))
    fi

    if [ "$status" -eq 0 ]; then
      echo "[ok] verified $checked overlay/test/config file(s) byte-for-byte"
    fi
    exit "$status"
    ;;

  revert)
    removed=0
    if [ -f "$MANIFEST_FILE" ]; then
      while IFS= read -r rel; do
        [ -z "$rel" ] && continue
        target="$EVO_RLT_REPO/$rel"
        if [ -f "$target" ]; then
          rm -f "$target"
          removed=$((removed + 1))
          dir="$(dirname "$target")"
          while [ "$dir" != "$EVO_RLT_REPO" ] && [ -d "$dir" ]; do
            rmdir "$dir" 2>/dev/null || break
            dir="$(dirname "$dir")"
          done
        fi
      done < "$MANIFEST_FILE"
      rm -f "$MANIFEST_FILE"
    fi
    echo "[ok] removed $removed overlay/test file(s)"

    if git -C "$EVO_RLT_REPO" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
      git -C "$EVO_RLT_REPO" apply --reverse "$PATCH_FILE"
      echo "[ok] reverted $(basename "$PATCH_FILE")"
    else
      echo "[skip] upstream patch is not currently applied"
    fi
    ;;
esac
