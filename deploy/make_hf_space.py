"""Assemble the files a Hugging Face Space needs into one folder.

Usage (from the project root):
    .venv\\Scripts\\python deploy\\make_hf_space.py <output folder>

Copies the Dockerfile and Space README, the package source, pyproject.toml and
the v5.1 ONNX model, and writes a .gitattributes that stores large files in Git LFS.
Never copies .env or API keys.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path("models/onnx/v5_1_deberta_base")


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    if out.exists() and any(out.iterdir()) and not (out / ".git").exists():
        sys.exit(f"{out} is not empty and is not a cloned Space; choose an empty folder.")
    out.mkdir(parents=True, exist_ok=True)

    for name in ("Dockerfile", "README.md"):
        shutil.copy2(ROOT / "deploy/hf_space" / name, out / name)
    shutil.copy2(ROOT / "pyproject.toml", out / "pyproject.toml")

    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", "research")
    shutil.copytree(ROOT / "src", out / "src", ignore=ignore, dirs_exist_ok=True)

    if not (ROOT / MODEL / "model.onnx").exists():
        sys.exit(f"Model not found at {ROOT / MODEL}")
    shutil.copytree(ROOT / MODEL, out / MODEL, dirs_exist_ok=True)

    (out / ".gitattributes").write_text(
        "*.onnx filter=lfs diff=lfs merge=lfs -text\n"
        "*.model filter=lfs diff=lfs merge=lfs -text\n"
        "tokenizer.json filter=lfs diff=lfs merge=lfs -text\n",
        encoding="utf-8",
    )
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and ".git" not in p.parts)
    print(f"Space files ready in {out} ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
