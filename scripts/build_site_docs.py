"""Stage bilingual Markdown sources into .site_docs/ for MkDocs Material + i18n.

Keeps GitHub Markdown navigation and MkDocs Material web navigation in sync
from a single source of truth without duplicating repository content.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE_DOCS = ROOT / ".site_docs"
GH_BLOB = "https://github.com/jesusfhdzcnd-ML/from-zero-to-ai-roadmap/blob/main"

LINK_RE = re.compile(r"(!?\[[^\]]*\])\(([^)]+)\)")
BADGE_LICENSE_RE = re.compile(r"\]\(LICENSE\)")


def is_raw_nav_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    # Top/bottom GitHub prev/next/language switcher bars
    if s.startswith("**English** | [Español]"):
        return True
    if s.startswith("[English](README.md) | **Español**"):
        return True
    if (" | " in s) and (
        "[← " in s
        or "[README](" in s
        or "[Portada](" in s
        or "[Español](es/" in s
        or "[English](" in s
    ):
        return True
    return False


def strip_raw_nav_bars(text: str) -> str:
    lines = text.splitlines()
    # Strip top nav bar (first non-empty line)
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    if start < len(lines) and is_raw_nav_line(lines[start]):
        lines[start] = ""
    # Strip bottom nav bar (and preceding standalone --- rule if present)
    end = len(lines) - 1
    while end >= 0 and not lines[end].strip():
        end -= 1
    if end >= 0 and is_raw_nav_line(lines[end]):
        lines[end] = ""
        prev = end - 1
        while prev >= 0 and not lines[prev].strip():
            prev -= 1
        if prev >= 0 and lines[prev].strip() == "---":
            lines[prev] = ""
    return "\n".join(lines).lstrip("\n") + "\n"


def rewrite_link_target(target: str) -> str:
    if target.startswith(("http://", "https://", "mailto:", "#")):
        return target

    # Preserve anchor fragment if present
    if "#" in target:
        path_part, anchor = target.split("#", 1)
        anchor = "#" + anchor
    else:
        path_part, anchor = target, ""

    # Normalize leading relative segments
    clean = path_part
    while clean.startswith("../"):
        clean = clean[3:]
    if clean.startswith("./"):
        clean = clean[2:]

    # Shared images/assets copied to .site_docs/outputs and .site_docs/assets
    if clean.startswith(("outputs/", "assets/")):
        return f"../{clean}{anchor}"

    # Repo files / code live on GitHub
    if clean.startswith(("src/", "scripts/", ".github/")) or clean in ("LICENSE", "CONTRIBUTING.md", "requirements.txt"):
        return f"{GH_BLOB}/{clean}{anchor}"

    # Docs pages live flat inside .site_docs/<lang>/
    if clean.startswith("docs/es/"):
        return f"{clean[len('docs/es/'):]}{anchor}"
    if clean.startswith("docs/"):
        return f"{clean[len('docs/'):]}{anchor}"
    if clean.startswith("es/"):
        return f"{clean[len('es/'):]}{anchor}"

    # Root README / RESOURCES mapped to index.md / resources.md
    if clean in ("README.md", "README.es.md"):
        return f"index.md{anchor}"
    if clean in ("RESOURCES.md", "RESOURCES.es.md"):
        return f"resources.md{anchor}"

    return target


def transform_markdown(text: str) -> str:
    text = strip_raw_nav_bars(text)
    text = BADGE_LICENSE_RE.sub(f"]({GH_BLOB}/LICENSE)", text)
    return LINK_RE.sub(lambda m: f"{m.group(1)}({rewrite_link_target(m.group(2).strip())})", text)


def write_page(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    content = src.read_text(encoding="utf-8")
    dst.write_text(transform_markdown(content), encoding="utf-8")


def main() -> None:
    if SITE_DOCS.exists():
        shutil.rmtree(SITE_DOCS)

    # Shared static directories
    for folder in ("outputs", "assets", "site_config"):
        shutil.copytree(ROOT / folder, SITE_DOCS / folder)

    # English edition
    write_page(ROOT / "README.md", SITE_DOCS / "en" / "index.md")
    write_page(ROOT / "RESOURCES.md", SITE_DOCS / "en" / "resources.md")
    for p in sorted((ROOT / "docs").glob("*.md")):
        write_page(p, SITE_DOCS / "en" / p.name)

    # Spanish edition
    write_page(ROOT / "README.es.md", SITE_DOCS / "es" / "index.md")
    write_page(ROOT / "RESOURCES.es.md", SITE_DOCS / "es" / "resources.md")
    for p in sorted((ROOT / "docs" / "es").glob("*.md")):
        write_page(p, SITE_DOCS / "es" / p.name)

    en_count = len(list((SITE_DOCS / "en").glob("*.md")))
    es_count = len(list((SITE_DOCS / "es").glob("*.md")))
    print(f"Staged .site_docs successfully: en={en_count} pages, es={es_count} pages.")


if __name__ == "__main__":
    main()
