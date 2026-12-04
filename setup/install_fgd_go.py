"""Install the tested FGD fixture compiler into a NEW user-owned directory."""

import argparse
import hashlib
import platform
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

VERSION = "go1.20.14"
FILENAME = VERSION + ".linux-amd64.tar.gz"
SHA256 = "ff445e48af27f93f66bd949ae060d97991c83e11289009d311f25426258f9c44"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="use a local, SHA256-verified Go archive")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise RuntimeError("this pinned installer supports Linux x86-64, including WSL2")
    destination = args.destination.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="flexfrag-go-", dir=destination.parent) as temp:
        if args.archive is not None:
            archive = args.archive.expanduser().resolve(strict=True)
            print("Using the local Go archive; no network download.", flush=True)
        else:
            archive = Path(temp) / FILENAME
            print("Downloading the pinned Go compiler; no GPU training.", flush=True)
            with urllib.request.urlopen("https://go.dev/dl/" + FILENAME, timeout=60) as response:
                with archive.open("wb") as output:
                    shutil.copyfileobj(response, output)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != SHA256:
            raise ValueError("Go archive SHA256 mismatch")
        unpack = Path(temp) / "unpack"
        unpack.mkdir()
        with tarfile.open(archive) as source:
            for member in source.getmembers():
                path = Path(member.name)
                if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
                    raise ValueError("unexpected toolchain archive member")
            source.extractall(unpack)
        # Never replace an existing installation, including an empty directory.
        destination.mkdir(exist_ok=False)
        for item in (unpack / "go").iterdir():
            shutil.move(str(item), destination / item.name)
    print(destination / "bin/go")
    print("Archive SHA256: " + SHA256)


if __name__ == "__main__":
    main()
