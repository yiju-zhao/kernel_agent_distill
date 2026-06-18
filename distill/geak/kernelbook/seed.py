from pathlib import Path
import shutil


def seed_triton_ascend(source, dest, version="v1"):
    source = Path(source)
    dest = Path(dest)
    version_root = dest / "skills" / "triton_ascend" / "versions" / version
    version_root.mkdir(parents=True, exist_ok=True)

    for filename in ("SKILL.md", "gotchas.md"):
        source_path = source / filename
        if source_path.exists():
            shutil.copy2(source_path, version_root / filename)

    templates_source = source / "templates"
    if templates_source.exists():
        templates_dest = dest / "templates"
        templates_dest.mkdir(parents=True, exist_ok=True)
        for template_path in templates_source.glob("*.py"):
            if template_path.is_file():
                shutil.copy2(template_path, templates_dest / template_path.name)

    current_path = dest / "skills" / "triton_ascend" / "current.txt"
    current_path.parent.mkdir(parents=True, exist_ok=True)
    current_path.write_text(f"{version}\n")
    return version_root
