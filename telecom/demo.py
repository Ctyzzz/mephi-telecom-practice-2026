"""Publish a self-contained, offline replay of measured holdout results."""

import json
import tempfile
from pathlib import Path


def write_text(path, content):
    out = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(out.name)
    try:
        with out:
            out.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def render(report, path):
    template = Path(__file__).with_name("demo_template.html").read_text(encoding="utf-8")
    data = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    write_text(path, template.replace("<!-- RESULT_DATA -->", data))
