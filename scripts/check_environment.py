"""Print a local environment snapshot without installing packages."""

import platform
import shutil
import subprocess
from importlib import metadata


def main():
    print("Python", platform.python_version(), flush=True)
    for package in ("pip", "torch", "torchvision", "numpy", "scipy", "Pillow", "PyYAML"):
        try:
            print(package, metadata.version(package), flush=True)
        except metadata.PackageNotFoundError:
            print(package, "not installed", flush=True)
    try:
        import torch

        print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
        print("CUDA available", torch.cuda.is_available())
        print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
    except (ImportError, OSError, RuntimeError) as error:
        print("PyTorch probe failed", error, flush=True)
    for command in (["git", "--version"], ["nvidia-smi"]):
        if shutil.which(command[0]):
            subprocess.run(command, check=False)
        else:
            print(command[0], "not found")


if __name__ == "__main__":
    main()
