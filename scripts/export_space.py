"""Build a clean folder for Hugging Face Spaces: backend + model code + Dockerfile, no weights/data.

Usage:  python scripts/export_space.py --out ../pavangpt-space
Then push that folder to your Space's git repository (see README, "Deploy the backend").
"""
import _bootstrap  # noqa: F401
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pt", "*.bin", "tokenizer.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output folder (created, or emptied if it exists)")
    out = Path(parser.parse_args().out).resolve()
    if out.exists():
        if (out / ".git").exists():  # keep an existing git repo, only replace the files
            for item in out.iterdir():
                if item.name != ".git":
                    shutil.rmtree(item) if item.is_dir() else item.unlink()
        else:
            shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    shutil.copytree(ROOT / "backend", out / "backend", ignore=IGNORE)
    shutil.copytree(ROOT / "ai_model", out / "ai_model",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pt", "*.bin", "tokenizer.json",
                                                  "datasets", "checkpoints", "config.demo.json"))
    (out / "ai_model" / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "ai_model" / "checkpoints" / ".gitkeep").touch()
    shutil.copy(ROOT / "Dockerfile", out / "Dockerfile")
    shutil.copy(ROOT / ".dockerignore", out / ".dockerignore")
    shutil.copy(ROOT / "deploy" / "hf_space_README.md", out / "README.md")
    (out / ".gitignore").write_text("__pycache__/\n*.pyc\n.env\nai_model/checkpoints/*\n!ai_model/checkpoints/.gitkeep\n*.pt\n*.bin\n")
    print(f"Space folder ready: {out}")
    for p in sorted(out.rglob("*")):
        if p.is_file() and ".git" not in p.parts:
            print("  ", p.relative_to(out))


if __name__ == "__main__":
    main()
