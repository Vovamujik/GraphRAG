"""Install missing BGE weights and vectors from the versioned release."""

import hashlib
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "Vovamujik/multihop-search"
VERSION = "v1.0.0"
ARCHIVE = "multihop-search-project.zip"
FILES = {
    "index/bge/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "index/dense_docs.npy": "6cad35589464ef6033152b7ba0624eb2d923a8fae7e671c46dd4ec87967aa3fa",
    "index/dense_sentences.npy": "367d6a40f31a185020fc44e96ca845dd5dd75d1bf2bd2460bed9a6a92ac8c75b",
}


def main():
    missing = [name for name in FILES if not (ROOT / name).is_file()]
    if not missing:
        return
    with tempfile.TemporaryDirectory(dir=ROOT / "index") as tmp:
        archive = Path(tmp) / ARCHIVE
        print("Загрузка весов и векторов из GitHub Releases…", flush=True)
        local = os.environ.get("MULTIHOP_ARCHIVE")
        if local:
            archive = Path(local)
        elif shutil.which("gh"):
            subprocess.run(
                [
                    "gh",
                    "release",
                    "download",
                    VERSION,
                    "--repo",
                    REPO,
                    "--pattern",
                    ARCHIVE,
                    "--output",
                    str(archive),
                ],
                check=True,
            )
        else:
            url = f"https://github.com/{REPO}/releases/download/{VERSION}/{ARCHIVE}"
            subprocess.run(
                ["curl", "-fL", "--retry", "2", url, "-o", str(archive)], check=True
            )
        with zipfile.ZipFile(archive) as z:
            for name in missing:
                part = Path(tmp) / Path(name).name
                # Accept archives with a renamed top-level directory.
                members = [
                    p for p in z.namelist() if p == name or p.endswith("/" + name)
                ]
                if len(members) != 1:
                    raise ValueError(
                        f"Expected exactly one copy of {name} in the archive"
                    )
                with z.open(members[0]) as src, part.open("wb") as target:
                    shutil.copyfileobj(src, target)
                with part.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != FILES[name]:
                        raise ValueError(f"SHA256 mismatch for {name}")
                part.replace(ROOT / name)


if __name__ == "__main__":
    main()
