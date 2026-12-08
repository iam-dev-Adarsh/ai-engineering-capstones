from __future__ import annotations

import hashlib
import urllib.error
import urllib.request
from pathlib import Path

DATA_URL = (
    "https://github.com/lerocha/chinook-database/releases/download/"
    "v1.4.5/Chinook_Sqlite.sqlite"
)
EXPECTED_SHA256 = "bdf635be69850bd3be09c9a2dbeef7ddfb80036bd3ef3381383cd03b61e4a61a"
DATABASE_PATH = Path(__file__).parent / "data" / "Chinook_Sqlite.sqlite"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_database(path: Path = DATABASE_PATH) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and sha256_file(path) == EXPECTED_SHA256:
        return EXPECTED_SHA256

    temporary_path = path.with_suffix(path.suffix + ".download")
    request = urllib.request.Request(
        DATA_URL,
        headers={"User-Agent": "ai-engineering-capstones/07"},
    )
    try:
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            temporary_path.open("wb") as target,
        ):
            while block := response.read(1024 * 1024):
                target.write(block)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f"Unable to download Chinook database: {error}") from error

    actual_hash = sha256_file(temporary_path)
    if actual_hash != EXPECTED_SHA256:
        temporary_path.unlink(missing_ok=True)
        raise ValueError(
            f"Chinook database checksum mismatch: expected {EXPECTED_SHA256}, "
            f"received {actual_hash}"
        )
    temporary_path.replace(path)
    return actual_hash


if __name__ == "__main__":
    print(f"Chinook database ready: {DATABASE_PATH}")
    print(f"SHA-256: {prepare_database()}")
