import json
from pathlib import Path
import shutil

_TEMPLATES_MANIFEST = ".triton_ascend_seeded.json"


def _replace_dir(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()
    path.mkdir(parents=True, exist_ok=True)


def _validate_version(version):
    version = str(version)
    path = Path(version)
    if (
        not version
        or path.is_absolute()
        or path.name != version
        or "/" in version
        or "\\" in version
        or version in {".", "..", "..."}
    ):
        raise ValueError("version must be a safe single relative path component")
    return version


def _validate_template_filename(filename):
    filename = str(filename)
    path = Path(filename)
    if (
        not filename
        or path.is_absolute()
        or path.name != filename
        or "/" in filename
        or "\\" in filename
        or filename in {".", ".."}
    ):
        raise ValueError("seeded template filename must be a safe single relative path component")
    return filename


def _validate_manifest_path(templates_dest):
    manifest_path = templates_dest / _TEMPLATES_MANIFEST
    templates_root = templates_dest.resolve(strict=False)
    manifest_resolved = manifest_path.resolve(strict=False)
    try:
        manifest_resolved.relative_to(templates_root)
    except ValueError as exc:
        raise ValueError("template manifest path must stay within templates directory") from exc
    return manifest_path


def _read_seeded_templates(manifest_path):
    if not manifest_path.exists():
        return []
    seeded = json.loads(manifest_path.read_text())
    if not isinstance(seeded, list):
        raise ValueError("seeded template manifest must be a list")
    return [_validate_template_filename(filename) for filename in seeded]


def _cleanup_seeded_templates(templates_dest, manifest_path):
    for filename in _read_seeded_templates(manifest_path):
        path = templates_dest / filename
        if path.is_file() or path.is_symlink():
            path.unlink()


def seed_triton_ascend(source, dest, version="v1"):
    source = Path(source)
    dest = Path(dest)
    version = _validate_version(version)
    version_root = dest / "skills" / "triton_ascend" / "versions" / version
    _replace_dir(version_root)

    for filename in ("SKILL.md", "gotchas.md"):
        source_path = source / filename
        if source_path.exists():
            shutil.copy2(source_path, version_root / filename)

    templates_source = source / "templates"
    templates_dest = dest / "templates"
    templates_dest.mkdir(parents=True, exist_ok=True)
    manifest_path = _validate_manifest_path(templates_dest)
    _cleanup_seeded_templates(templates_dest, manifest_path)
    seeded_templates = []
    if templates_source.exists():
        for template_path in sorted(templates_source.glob("*.py")):
            if template_path.is_file():
                shutil.copy2(template_path, templates_dest / template_path.name)
                seeded_templates.append(template_path.name)
    manifest_path.write_text(json.dumps(seeded_templates, indent=2) + "\n")

    current_path = dest / "skills" / "triton_ascend" / "current.txt"
    current_path.parent.mkdir(parents=True, exist_ok=True)
    current_path.write_text(f"{version}\n")
    return version_root
