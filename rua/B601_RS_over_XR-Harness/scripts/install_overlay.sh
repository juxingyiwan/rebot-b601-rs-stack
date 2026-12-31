#!/usr/bin/env bash
set -euo pipefail

# Install, verify (--check), or revert (--revert) the ReBot B601-RS RAP v3 adapter,
# runtime platform patch, and unit tests into $XR_HARNESS_REPO (pinned commit 4156958d).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

OVERLAY_DIR="$PKG_ROOT/overlay"
TESTS_DIR="$PKG_ROOT/tests"
MANIFEST_FILE="$XR_HARNESS_REPO/.b601_xr_overlay_manifest"
PTH_NAME="xr_b601_obs_fix.pth"

MODE="apply"
REQUIRE_PLATFORM_HOOK=0
for arg in "$@"; do
  case "$arg" in
    --check) MODE="check" ;;
    --revert) MODE="revert" ;;
    --require-platform-hook) REQUIRE_PLATFORM_HOOK=1 ;;
    -h|--help)
      echo "Usage: bash scripts/install_overlay.sh [--check|--revert] [--require-platform-hook]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      echo "Usage: bash scripts/install_overlay.sh [--check|--revert] [--require-platform-hook]" >&2
      exit 2
      ;;
  esac
done

if [ ! -d "$XR_HARNESS_REPO/.git" ]; then
  echo "ERROR: XR_HARNESS_REPO is not a git checkout: $XR_HARNESS_REPO" >&2
  echo "Clone $XR_HARNESS_UPSTREAM_URL and checkout $XR_HARNESS_UPSTREAM_COMMIT first." >&2
  exit 1
fi

collect_files() {
  local base="$1"
  if [ -d "$base" ]; then
    (cd "$base" && find . -type f ! -name '.gitkeep' ! -name '*.pyc' ! -path '*/__pycache__/*' | sed 's|^\./||' | sort)
  fi
}

resolve_platform_pth() {
  if [ -n "${XR_PLATFORM_PY:-}" ] && [ -x "${XR_PLATFORM_PY}" ]; then
    "$XR_PLATFORM_PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])" 2>/dev/null || true
  fi
}

expected_pth_content() {
  printf '%s/adapters\nimport xr_b601_platform_patch; xr_b601_platform_patch.install()\n' "$XR_HARNESS_REPO"
}

case "$MODE" in
  apply)
    tmp_manifest="$(mktemp)"
    trap 'rm -f "$tmp_manifest"' EXIT
    copied=0

    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      mkdir -p "$XR_HARNESS_REPO/adapters/$(dirname "$rel")"
      cp -f "$OVERLAY_DIR/$rel" "$XR_HARNESS_REPO/adapters/$rel"
      echo "adapters/$rel" >> "$tmp_manifest"
      copied=$((copied + 1))
    done < <(collect_files "$OVERLAY_DIR")

    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      mkdir -p "$XR_HARNESS_REPO/tests/rebot_b601_rap/$(dirname "$rel")"
      cp -f "$TESTS_DIR/$rel" "$XR_HARNESS_REPO/tests/rebot_b601_rap/$rel"
      echo "tests/rebot_b601_rap/$rel" >> "$tmp_manifest"
      copied=$((copied + 1))
    done < <(collect_files "$TESTS_DIR")

    sort -u "$tmp_manifest" > "$MANIFEST_FILE"
    echo "[ok] installed $copied overlay/test file(s) -> $XR_HARNESS_REPO"

    purelib="$(resolve_platform_pth)"
    if [ -n "$purelib" ] && [ -d "$purelib" ]; then
      expected_pth_content > "$purelib/$PTH_NAME"
      echo "[ok] installed $purelib/$PTH_NAME"
    elif [ -n "${XR_PLATFORM_PY:-}" ] || [ "$REQUIRE_PLATFORM_HOOK" -eq 1 ]; then
      echo "ERROR: XR_PLATFORM_PY is set or --require-platform-hook given, but purelib could not be resolved for $PTH_NAME: ${XR_PLATFORM_PY:-<unset>}" >&2
      exit 1
    else
      echo "[warn] XR_PLATFORM_PY unset; skipped $PTH_NAME runtime hook (set XR_PLATFORM_PY to enable atomic snapshots)"
    fi
    ;;

  check)
    status=0
    checked=0

    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      if [ ! -f "$XR_HARNESS_REPO/adapters/$rel" ] || ! cmp -s "$OVERLAY_DIR/$rel" "$XR_HARNESS_REPO/adapters/$rel"; then
        echo "[fail] overlay mismatch: adapters/$rel" >&2
        status=1
      fi
      checked=$((checked + 1))
    done < <(collect_files "$OVERLAY_DIR")

    while IFS= read -r rel; do
      [ -z "$rel" ] && continue
      if [ ! -f "$XR_HARNESS_REPO/tests/rebot_b601_rap/$rel" ] || ! cmp -s "$TESTS_DIR/$rel" "$XR_HARNESS_REPO/tests/rebot_b601_rap/$rel"; then
        echo "[fail] test mismatch: tests/rebot_b601_rap/$rel" >&2
        status=1
      fi
      checked=$((checked + 1))
    done < <(collect_files "$TESTS_DIR")

    purelib="$(resolve_platform_pth)"
    if [ -n "$purelib" ] && [ -d "$purelib" ]; then
      if [ ! -f "$purelib/$PTH_NAME" ] || [ "$(cat "$purelib/$PTH_NAME")" != "$(expected_pth_content)" ]; then
        echo "[fail] platform hook mismatch: $purelib/$PTH_NAME" >&2
        status=1
      else
        echo "[ok] verified $purelib/$PTH_NAME"
      fi
    fi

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
        target="$XR_HARNESS_REPO/$rel"
        if [ -f "$target" ]; then
          rm -f "$target"
          removed=$((removed + 1))
          dir="$(dirname "$target")"
          while [ "$dir" != "$XR_HARNESS_REPO" ] && [ -d "$dir" ]; do
            rmdir "$dir" 2>/dev/null || break
            dir="$(dirname "$dir")"
          done
        fi
      done < "$MANIFEST_FILE"
      rm -f "$MANIFEST_FILE"
    fi
    echo "[ok] removed $removed overlay/test file(s)"

    purelib="$(resolve_platform_pth)"
    if [ -n "$purelib" ] && [ -f "$purelib/$PTH_NAME" ]; then
      rm -f "$purelib/$PTH_NAME"
      echo "[ok] removed $purelib/$PTH_NAME"
    fi
    ;;
esac
