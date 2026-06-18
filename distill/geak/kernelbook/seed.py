from pathlib import Path
import shutil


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
    _replace_dir(templates_dest)
    if templates_source.exists():
        for template_path in sorted(templates_source.glob("*.py")):
            if template_path.is_file():
                shutil.copy2(template_path, templates_dest / template_path.name)

    current_path = dest / "skills" / "triton_ascend" / "current.txt"
    current_path.parent.mkdir(parents=True, exist_ok=True)
    current_path.write_text(f"{version}\n")
    return version_root
