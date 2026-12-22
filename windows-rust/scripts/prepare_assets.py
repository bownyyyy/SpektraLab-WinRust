"""Stage the local SpektraLab resources needed by the Windows Rust port."""
import csv
import hashlib
from pathlib import Path
import tempfile

try:
    from compression.zstd import compress
except ImportError:
    try:
        from zstandard import ZstdCompressor
    except ImportError:
        raise SystemExit(
            "Use Python 3.14+ with compression.zstd, or install the optional "
            "module with python -m pip install zstandard."
        ) from None
    compress = ZstdCompressor(level=3).compress

PORT = Path(__file__).resolve().parents[1]
FORK = PORT.parent
ASSETS = PORT / "assets" / "spektralab"


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def checked_bytes(path, expected):
    data = path.read_bytes()
    if blob_id(data) == expected:
        return data
    # Git checkouts can change text line endings. Six JSON inputs use CRLF in Git.
    if path.suffix.lower() in {".json", ".txt", ".md", ".cube", ".lgpl"} or path.name == "LICENSE":
        lf = data.replace(b"\r\n", b"\n")
        for candidate in (lf, lf.replace(b"\n", b"\r\n")):
            if blob_id(candidate) == expected:
                return candidate
    raise SystemExit(f"Unexpected asset contents in {path}. Check docs/ASSET_SOURCES.tsv.")


def main():
    pending = {}
    with (PORT / "docs/ASSET_SOURCES.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            mode = row["mode"]
            if mode == "local":
                continue
            if mode == "tracked":
                checked_bytes(PORT / row["destination"], row["git_blob"])
                continue
            source = (FORK / row["source"]).resolve()
            dest = (PORT / row["destination"]).resolve()
            if (not source.is_relative_to(FORK) or not dest.is_relative_to(ASSETS)
                    or dest.is_relative_to(ASSETS / "i18n") or dest.suffix == ".manifest"
                    or dest in pending or mode not in {"copy", "copy-lf", "zstd", "zstd-lf"}):
                raise SystemExit(f"Invalid staging row for {dest}")
            data = checked_bytes(source, row["git_blob"])
            pending[dest] = compress(data) if mode.startswith("zstd") else data

    changed = 0
    for path, data in pending.items():
        if path.is_file() and path.read_bytes() == data:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        try:
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        changed += 1
    print(f"Verified {len(pending)} upstream resources. Updated {changed} local copies.")


if __name__ == "__main__":
    main()
