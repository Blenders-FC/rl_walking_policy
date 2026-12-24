"""Fetch the pinned baseline checkpoint outside the Git working tree."""

import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

URL = "https://huggingface.co/YauhenBichel/op3-humanoid-walking-ppo/resolve/main/baseline/policy.npz"
SHA256 = "9546d5a2a33210157ccb2c8538009794371b33c3fcc800bcb53e5266cd8c343d"


def download(path=None):
    destination = Path(path or Path.home() / ".local/share/blendersfc/rl-walking/baseline/policy.npz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=60) as response, tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        digest = hashlib.sha256()
        while chunk := response.read(1024 * 1024):
            tmp.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        temp_path.unlink(missing_ok=True)
        raise ValueError(f"checkpoint SHA-256 mismatch: {digest.hexdigest()}")
    os.replace(temp_path, destination)
    return destination


def main():
    print(download())
    print(SHA256)
