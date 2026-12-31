"""Check local inline Markdown links in the public documentation."""
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[1]
documents = [root / "README.md", root / "THIRD_PARTY.md", root / "src/xepa-bindings/README.md"]
documents.extend(sorted((root / "docs").rglob("*.md")))
missing = []
for doc in documents:
    code = False
    for line_no, line in enumerate(doc.read_text().splitlines(), 1):
        if line.lstrip().startswith(("```", "~~~")):
            code = not code
        if code:
            continue
        for target in re.findall(r"\]\(([^)\s]+)\)", line):
            url = urlsplit(target)
            if url.scheme or url.netloc or not url.path:
                continue
            path = (doc.parent / unquote(url.path)).resolve()
            if not path.is_relative_to(root) or not path.exists():
                missing.append(f"{doc.relative_to(root)}:{line_no} {target}")
if missing:
    sys.exit("\n".join(missing))
print(f"Checked local links in {len(documents)} documents")
