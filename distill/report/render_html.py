"""Render findings + figures into one self-contained HTML file."""
import base64

from jinja2 import Template


def _b64(path: str) -> str:
    with open(path, "rb") as fh:
        data = base64.b64encode(fh.read()).decode()
    return "data:image/png;base64," + data


def render(findings, figures, template_path, out_path):
    with open(template_path) as fh:
        tmpl_src = fh.read()
    # Autoescape is off intentionally: findings contain no HTML-special chars; inputs are trusted local data.
    tmpl = Template(tmpl_src)
    img = {k: _b64(v) for k, v in figures.items()}
    html = tmpl.render(f=findings, img=img)
    with open(out_path, "w") as fh:
        fh.write(html)
    return out_path
