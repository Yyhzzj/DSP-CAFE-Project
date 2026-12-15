"""Validate the repository without importing training dependencies."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = "third_party/CAFE"
URL = "https://github.com/JunboKe0619/CAFE"
FILES = """
README.md CONTRIBUTING.md requirements.txt .gitignore .gitattributes .gitmodules
configs/README.md configs/template.yaml configs/experiments/.gitkeep
docs/environment.md docs/official_code_version.md docs/interface_spec.md
docs/experiment_protocol.md scripts/check_environment.py scripts/check_project.py
datasets.py train.py .github/PULL_REQUEST_TEMPLATE.md
.github/ISSUE_TEMPLATE/task.md .github/ISSUE_TEMPLATE/bug_report.md
""".split()
FILES += [f"{folder}/README.md" for folder in (
    "data", "models", "metrics", "losses", "results", "tests",
    "experiments/A_integration", "experiments/B_model_tests",
    "experiments/C_image_fitting", "experiments/D_fft_optimization",
    "experiments/E_frequency_analysis",
)]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()


def main():
    for name in FILES:
        content = (ROOT / name).read_text(encoding="utf-8")
        if not content.strip() and not name.endswith(".gitkeep"):
            raise SystemExit(f"Empty file: {name}")
        if name.endswith(".py"):
            compile(content, name, "exec")
    if git("config", "-f", ".gitmodules", "--get", f"submodule.{SUB}.url") != URL:
        raise SystemExit("Unexpected CAFE URL")
    if not (ROOT / SUB / ".git").exists():
        raise SystemExit("Run git submodule update --init --recursive")
    head = git("-C", SUB, "rev-parse", "HEAD")
    if git("ls-files", "--stage", SUB).split() != ["160000", head, "0", SUB]:
        raise SystemExit("CAFE index mismatch")
    if head not in (ROOT / "docs/official_code_version.md").read_text(encoding="utf-8"):
        raise SystemExit("CAFE version missing from documentation")
    if git("-C", SUB, "status", "--porcelain"):
        raise SystemExit("CAFE has local changes")
    print(f"OK: {len(FILES)} files, CAFE {head}")


if __name__ == "__main__":
    main()
