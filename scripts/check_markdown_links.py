"""Fail if a relative link in a tracked Markdown file points to a missing path.

External URLs and ``#heading`` anchors are not checked, so the result depends only
on the checkout.

Run from the repository root:  python scripts/check_markdown_links.py
"""

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

FENCED_BLOCK = re.compile(r"^ *(```+|~~~+).*?^ *\1", re.MULTILINE | re.DOTALL)
INLINE_CODE = re.compile(r"`[^`\n]+`")
LINK_TARGET = re.compile(r"\]\(<?([^)\s>]+)")
EXTERNAL = re.compile(r"[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def main() -> int:
    files = subprocess.run(
        ["git", "ls-files", "-z", "*.md"], check=True, capture_output=True, text=True
    ).stdout.split("\0")[:-1]
    if not files:
        print("no tracked Markdown files; run from the repository root", file=sys.stderr)
        return 1
    checked = 0
    broken = []
    for file in files:
        text = FENCED_BLOCK.sub("", Path(file).read_text(encoding="utf-8"))
        for target in LINK_TARGET.findall(INLINE_CODE.sub("code", text)):
            path = unquote(target.partition("#")[0])
            if not path or EXTERNAL.match(path):
                continue
            checked += 1
            if not (Path(file).parent / path).exists():
                broken.append(f"{file}: broken link '{target}'")
    print("\n".join(broken), end="\n" if broken else "")
    print(f"{len(files)} Markdown files, {checked} relative links checked, {len(broken)} broken")
    return bool(broken)


if __name__ == "__main__":
    raise SystemExit(main())
