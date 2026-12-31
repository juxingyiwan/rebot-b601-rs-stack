#!/usr/bin/env python3
"""Automated repository spec, sanitization, link/anchor, syntax, line-ending, mode, and size audit."""

from __future__ import annotations

import ast
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOCAL_BLOCKLIST_PATH = ROOT / ".audit_blocklist.local"

TEXT_SUFFIXES = {
    ".md", ".py", ".sh", ".json", ".toml", ".yml", ".yaml",
    ".html", ".js", ".css", ".xml", ".txt", ".patch", ".ini",
    ".cff", ".cfg", ".conf", ".env", ".csv", ".rst", ".ipynb",
}

SENSITIVE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("secret_or_token", re.compile(
        r"ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
        r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[bp]-[A-Za-z0-9-]{10,}|"
        r"sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|"
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    )),
    ("private_host_path", re.compile(
        r"(?:^|[\s\"'(=:,])(?:/home/(?!runner/)[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|/root/|/srv/|/mnt/|/data/|/opt/|~/|C:\\)"
    )),
    ("excluded_research_ref", re.compile(
        r"(?i)(?:sg|base|spatial)ttt|ACL_[1-6]|acl3_pilot"
    )),
]

IPV4_ADDRESS_RE = re.compile(
    r"(?<!==)(?<!>=)(?<!<=)(?<!~=)(?<!!=)(?<![0-9.vV])"
    r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?![0-9.])"
)

DOC_TEMPLATE_LEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("loopback_ip", re.compile(r"\b(?:127\.0\.0\.1|0\.0\.0\.0)\b")),
    ("host_or_temp_path", re.compile(
        r"(?:^|[\s\"'(=:,`])(?:/tmp/|/dev/v4l/by-id|/dev/ttyACM|platform-venv|rebot-can0\.lock)|\.cache/evo-rlt"
    )),
    ("literal_service_port", re.compile(
        r"(?<![0-9A-Za-z_])(?<!:):(?:102[4-9]|10[3-9]\d|1[1-9]\d{2}|[2-9]\d{3}|[1-5]\d{4}|6[0-4]\d{3}|65[0-4]\d{2}|655[0-2]\d|6553[0-5])\b(?![0-9A-Za-z_:])"
        r"|\b(?:server_port|monitor_port|display_port|env_port|actor_port|port)\b[\"']?\s*[:=]\s*[\"']?(?:102[4-9]|10[3-9]\d|1[1-9]\d{2}|[2-9]\d{3}|[1-5]\d{4}|6[0-4]\d{3}|65[0-4]\d{2}|655[0-2]\d|6553[0-5])\b",
        re.IGNORECASE,
    )),
]

EXPLICIT_TEMP_PATH_RE = re.compile(r"(?:^|[\s\"'(=:,])/tmp/")

BRANDING_PATTERN = re.compile(
    r"\b(?:portfolio|job[- ]hunting|recruiter)\b|求职|作品集|简历|面试",
    re.IGNORECASE,
)

OBSOLETE_MODULES_RE = re.compile(r"\bmodules/")

REQUIRED_ROOT_FILES = (
    "README.md",
    "README.zh-CN.md",
    "REPO_SPEC.md",
    "LICENSE",
    "NOTICE.md",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CITATION.cff",
    ".gitattributes",
    ".github/workflows/ci.yml",
    "data/README.md",
)

REQUIRED_CATEGORY_READMES = (
    "vla+rl/README.md",
    "rua/README.md",
    "wam/README.md",
    "vla/README.md",
    "tools/README.md",
)

FULL_PACKAGES = (
    "vla+rl/B601_RS_over_Evo-RLT",
    "rua/B601_RS_over_uni-robot-agent",
    "rua/B601_RS_over_XR-Harness",
    "wam/B601_RS_over_Cosmos-Policy",
)

FULL_PKG_FILES = (
    "README.md",
    "QUICKSTART.md",
    "config.sh",
    "patches/PATCH_MANIFEST.md",
    "scripts/install_overlay.sh",
)

FULL_PKG_DIRS = (
    "overlay",
    "compat",
    "configs",
    "tests",
)

LIGHTWEIGHT_PACKAGES = (
    "wam/B601_RS_over_FastWAM",
    "vla/B601_RS_over_Wall-OSS-0.5",
)

TOOL_PACKAGES = (
    "tools/apriltag_camera_align",
)

LF_SUFFIXES = {
    ".sh", ".patch", ".py", ".md", ".json", ".toml",
    ".yml", ".yaml", ".ini", ".txt", ".cff", ".html", ".svg",
}

MD_LINK_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)|\[[^\]]+\]\(([^)]+)\)")
HTML_SRC_RE = re.compile(r"""(?:src|href)=["']([^"']+)["']""")
HTML_ID_RE = re.compile(r"""<a\s+[^>]*\bid=["']([^"']+)["']""")
HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


def load_local_blocklist() -> list[tuple[str, re.Pattern[str]]]:
    """Optionally load gitignored host-specific terms from .audit_blocklist.local."""
    if not LOCAL_BLOCKLIST_PATH.is_file():
        return []
    pats: list[tuple[str, re.Pattern[str]]] = []
    for raw in LOCAL_BLOCKLIST_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        term = raw.strip()
        if not term or term.startswith("#"):
            continue
        pats.append(("local_blocklist", re.compile(re.escape(term), re.IGNORECASE)))
    return pats


def iter_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        if ".git" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if p.resolve() == LOCAL_BLOCKLIST_PATH.resolve():
            continue
        files.append(p)
    return files


def check_structure() -> list[str]:
    errors: list[str] = []
    if (ROOT / "modules").exists():
        errors.append("[SPEC] Obsolete top-level 'modules/' directory still exists")
    if (ROOT / "agentic_robot").exists():
        errors.append("[SPEC] Obsolete top-level 'agentic_robot/' directory still exists; use 'rua/'")
    for rel in REQUIRED_ROOT_FILES + REQUIRED_CATEGORY_READMES:
        if not (ROOT / rel).is_file():
            errors.append(f"[SPEC] Missing required file: {rel}")
    for pkg in FULL_PACKAGES:
        base = ROOT / pkg
        for rel in FULL_PKG_FILES:
            if not (base / rel).is_file():
                errors.append(f"[SPEC] Missing full-package file: {pkg}/{rel}")
        for rel in FULL_PKG_DIRS:
            if not (base / rel).is_dir():
                errors.append(f"[SPEC] Missing full-package dir: {pkg}/{rel}")
    for pkg in LIGHTWEIGHT_PACKAGES:
        for rel in ("README.md", "QUICKSTART.md"):
            if not (ROOT / pkg / rel).is_file():
                errors.append(f"[SPEC] Missing lightweight-package file: {pkg}/{rel}")
    for pkg in TOOL_PACKAGES:
        for rel in ("README.md", "QUICKSTART.md"):
            if not (ROOT / pkg / rel).is_file():
                errors.append(f"[SPEC] Missing tool-package file: {pkg}/{rel}")
        if not (ROOT / pkg / "tests").is_dir():
            errors.append(f"[SPEC] Missing tool-package dir: {pkg}/tests")
    return errors


def check_line_endings_and_modes(files: list[pathlib.Path]) -> list[str]:
    errors: list[str] = []
    for p in files:
        if p.suffix.lower() in LF_SUFFIXES:
            if b"\r\n" in p.read_bytes():
                rel = p.relative_to(ROOT).as_posix()
                errors.append(f"[CRLF] {rel}: must use LF line endings")
    if (ROOT / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-s", "--", "*.sh"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            errors.append(f"[MODE] git ls-files failed: {proc.stderr.strip()}")
        else:
            for line in proc.stdout.splitlines():
                parts = line.split(None, 3)
                if len(parts) == 4 and parts[0] != "100755":
                    errors.append(f"[MODE] {parts[3]}: expected 100755, got {parts[0]}")
        # Verify git index stores LF for all declared LF text types
        eol_proc = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "--eol"],
            capture_output=True,
            text=True,
            check=False,
        )
        if eol_proc.returncode == 0:
            for line in eol_proc.stdout.splitlines():
                if "\t" not in line:
                    continue
                meta, path = line.split("\t", 1)
                if pathlib.PurePosixPath(path).suffix.lower() in LF_SUFFIXES and "i/crlf" in meta:
                    errors.append(f"[INDEX_CRLF] {path}: git index contains CRLF ({meta.strip()})")
    return errors


def scan_sensitive(files: list[pathlib.Path]) -> list[str]:
    errors: list[str] = []
    self_path = pathlib.Path(__file__).resolve()
    patterns = SENSITIVE_PATTERNS + load_local_blocklist()
    for p in files:
        if p.resolve() == self_path or p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        rel = p.relative_to(ROOT).as_posix()
        is_patch = p.suffix.lower() == ".patch"
        is_test = "/tests/" in f"/{rel}" or rel.startswith("tests/")
        is_doc_or_tpl = (
            p.suffix.lower() == ".md"
            or ".example." in p.name
            or p.name == "config.sh"
        )
        is_req = p.name == "requirements.txt"
        for lineno, line in enumerate(txt.splitlines(), 1):
            if is_patch and line.startswith("-") and not line.startswith("---"):
                continue
            for label, pat in patterns:
                m = pat.search(line)
                if m:
                    errors.append(f"[SENSITIVE:{label}] {rel}:{lineno}: {m.group(0)!r} in {line.strip()[:120]}")
            if not is_req:
                for mip in IPV4_ADDRESS_RE.finditer(line):
                    ip = mip.group(0)
                    if ip == "127.0.0.1" and is_test:
                        continue
                    errors.append(f"[SENSITIVE:ipv4_address] {rel}:{lineno}: {ip!r} in {line.strip()[:120]}")
            if not is_patch and (p.suffix.lower() in (".sh", ".yml", ".yaml")):
                mt = EXPLICIT_TEMP_PATH_RE.search(line)
                if mt:
                    errors.append(f"[SENSITIVE:temp_path] {rel}:{lineno}: {mt.group(0)!r} in {line.strip()[:120]}")
            if is_doc_or_tpl:
                for label, pat in DOC_TEMPLATE_LEAK_PATTERNS:
                    md = pat.search(line)
                    if md:
                        errors.append(f"[SANITIZE:{label}] {rel}:{lineno}: {md.group(0)!r} in {line.strip()[:120]}")
    return errors


def scan_markdown_rules(files: list[pathlib.Path]) -> list[str]:
    errors: list[str] = []
    for p in files:
        if p.suffix.lower() != ".md":
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        rel = p.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(txt.splitlines(), 1):
            mb = BRANDING_PATTERN.search(line)
            if mb:
                errors.append(f"[BRANDING] {rel}:{lineno}: {mb.group(0)!r} in {line.strip()[:120]}")
            mm = OBSOLETE_MODULES_RE.search(line)
            if mm:
                errors.append(f"[OBSOLETE_PATH] {rel}:{lineno}: {mm.group(0)!r} in {line.strip()[:120]}")
    return errors


def is_external(target: str) -> bool:
    t = target.strip()
    return (
        not t
        or t.startswith(("http://", "https://", "mailto:", "data:", "file://", "tel:"))
    )


def strip_code_fences(md_text: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in md_text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


def collect_anchors(md_text: str) -> set[str]:
    anchors = set(HTML_ID_RE.findall(md_text))
    for heading in HEADING_RE.findall(md_text):
        slug = re.sub(r"[^\w\s\-\u4e00-\u9fff]", "", heading.lower()).strip()
        slug = re.sub(r"\s+", "-", slug)
        if slug:
            anchors.add(slug)
    return anchors


def check_links(files: list[pathlib.Path]) -> list[str]:
    errors: list[str] = []
    anchor_cache: dict[pathlib.Path, set[str]] = {}

    def get_anchors(md_path: pathlib.Path) -> set[str]:
        rp = md_path.resolve()
        if rp not in anchor_cache:
            anchor_cache[rp] = collect_anchors(strip_code_fences(rp.read_text(encoding="utf-8", errors="replace")))
        return anchor_cache[rp]

    for p in files:
        if p.suffix.lower() != ".md":
            continue
        raw = strip_code_fences(p.read_text(encoding="utf-8", errors="replace"))
        rel = p.relative_to(ROOT).as_posix()
        targets: list[str] = []
        for m in MD_LINK_RE.finditer(raw):
            targets.append(m.group(1) or m.group(2))
        for m in HTML_SRC_RE.finditer(raw):
            targets.append(m.group(1))
        for tgt in targets:
            tgt_clean = tgt.strip().split(" ", 1)[0]
            if is_external(tgt_clean):
                continue
            if "#" in tgt_clean:
                path_part, fragment = tgt_clean.split("#", 1)
                fragment = fragment.split("?", 1)[0]
            else:
                path_part, fragment = tgt_clean.split("?", 1)[0], ""
            target_file = p.resolve() if not path_part else (p.parent / path_part).resolve()
            if path_part and not target_file.exists():
                errors.append(f"[BROKEN_LINK] {rel}: {tgt_clean}")
                continue
            if fragment and target_file.is_file() and target_file.suffix.lower() == ".md":
                if fragment not in get_anchors(target_file):
                    errors.append(f"[BROKEN_ANCHOR] {rel}: {tgt_clean}")
    return errors


def check_python_syntax(files: list[pathlib.Path]) -> list[str]:
    """Read-only syntax check using compile() (writes no __pycache__ bytecode)."""
    errors: list[str] = []
    for p in files:
        if p.suffix != ".py":
            continue
        rel = p.relative_to(ROOT).as_posix()
        try:
            src = p.read_text(encoding="utf-8")
            ast.parse(src, filename=rel)
            compile(src, rel, "exec")
        except Exception as exc:
            errors.append(f"[SYNTAX] {rel}: {exc}")
    return errors


def print_summary(files: list[pathlib.Path]) -> list[str]:
    errors: list[str] = []
    total_bytes = sum(p.stat().st_size for p in files)
    by_top: dict[str, int] = {}
    for p in files:
        parts = p.relative_to(ROOT).parts
        key = parts[0] if len(parts) > 1 else "(root)"
        by_top[key] = by_top.get(key, 0) + 1
    print(f"=== REPO SUMMARY: {len(files)} files, {total_bytes / 1024 / 1024:.2f} MB ===")
    for k, v in sorted(by_top.items()):
        print(f"  {k:20s}: {v} files")
    for p in files:
        sz_mb = p.stat().st_size / 1024 / 1024
        rel = p.relative_to(ROOT).as_posix()
        if p.suffix.lower() == ".gif" and sz_mb > 4.8:
            errors.append(f"[SIZE] {rel} exceeds 4.8 MB GitHub GIF inline limit ({sz_mb:.2f} MB)")
        elif sz_mb > 10.0:
            errors.append(f"[SIZE] {rel} exceeds 10 MB ({sz_mb:.2f} MB)")
    largest = sorted(files, key=lambda x: x.stat().st_size, reverse=True)[:5]
    print("=== LARGEST FILES ===")
    for p in largest:
        sz_mb = p.stat().st_size / 1024 / 1024
        rel = p.relative_to(ROOT).as_posix()
        print(f"  {sz_mb:6.2f} MB  {rel}")
    return errors


def main() -> int:
    files = iter_files()
    errors: list[str] = []
    errors.extend(print_summary(files))
    errors.extend(check_structure())
    errors.extend(check_line_endings_and_modes(files))
    errors.extend(scan_sensitive(files))
    errors.extend(scan_markdown_rules(files))
    errors.extend(check_links(files))
    errors.extend(check_python_syntax(files))

    if errors:
        print(f"\nAUDIT FAILED ({len(errors)} issue(s)):")
        for e in errors[:100]:
            print(" ", e)
        if len(errors) > 100:
            print(f"  ... and {len(errors) - 100} more")
        return 1
    print(
        "\nAUDIT PASSED: spec contract OK, LF & +x OK, 0 obsolete refs, 0 sensitive leaks, "
        "0 branding leaks, 0 broken links/anchors, 0 syntax errors, all files <= limits."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
