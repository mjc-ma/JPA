"""Download missing JPA inputs or check a local installation against assets.json."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "assets.json"
PROFILES = ("nudity", "violence")
CHUNK_SIZE = 32 << 20


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def curl(url, output, limit, *options):
    return subprocess.check_output(
        [
            "curl",
            "--disable",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--retry",
            "4",
            "--connect-timeout",
            "20",
            "--max-time",
            "900",
            "--max-filesize",
            # Small hub files may have a redirect response larger than the file.
            str(max(limit, 16 << 10)),
            "--output",
            str(output),
            *options,
            url,
        ]
    )


def get_range(url, start, end, total, output):
    """Fetch a bounded piece. Stop if the server ignores the byte range."""
    headers = (
        curl(url, output, end - start, "--range", f"{start}-{end - 1}", "--dump-header", "-")
        .decode("latin-1")
        .lower()
        .splitlines()
    )
    if (
        output.stat().st_size != end - start
        or f"content-range: bytes {start}-{end - 1}/{total}" not in headers
    ):
        raise ValueError(f"Unexpected response for bytes {start}..{end - 1}")


def fetch_chunks(asset, target, staging, workers):
    """Keep completed byte ranges across retries, even for a member inside the ZIP."""
    offset = asset.get("data_offset", 0)
    length = asset.get("compressed_bytes", asset["bytes"])
    total = asset.get("archive_bytes", length)
    cache = target.parent / f".{target.name}.{asset['sha256'][:16]}.parts"
    if cache.is_symlink():
        raise ValueError(f"Invalid download cache {cache}")
    cache.mkdir(exist_ok=True)
    starts = range(offset, offset + length, CHUNK_SIZE)

    def fetch(start):
        end = min(start + CHUNK_SIZE, offset + length)
        part = cache / f"{start}-{end}"
        if part.is_file() and not part.is_symlink() and part.stat().st_size == end - start:
            return part
        tmp = staging / part.name
        get_range(asset["url"], start, end, total, tmp)
        tmp.replace(part)
        return part

    parts = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(starts), workers):
            parts.extend(pool.map(fetch, starts[i : i + workers]))
            print(f"{target.name}  {len(parts)}/{len(starts)} parts", flush=True)
    return parts


def assemble(asset, parts, staged):
    """Join ranges in order and decompress the Violence ZIP member if needed."""
    inflater = zlib.decompressobj(-15) if asset.get("method") == "deflate" else None
    crc = 0
    with staged.open("wb") as out:
        for part in parts:
            with part.open("rb") as stream:
                if inflater is None:
                    shutil.copyfileobj(stream, out, 1 << 20)
                    continue
                for data in iter(lambda: stream.read(1 << 20), b""):
                    decoded = inflater.decompress(data)
                    if out.tell() + len(decoded) > asset["bytes"]:
                        raise ValueError("ESD member exceeds its recorded size")
                    crc = zlib.crc32(decoded, crc)
                    out.write(decoded)
    if inflater and (not inflater.eof or inflater.unused_data or f"{crc:08x}" != asset["crc32"]):
        raise ValueError("Invalid compressed ESD member")


def discard_chunks(parts):
    for part in parts:
        part.unlink(missing_ok=True)
    if parts:
        with suppress(OSError):
            parts[0].parent.rmdir()


def download(asset, target, *, workers=4):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "staged"
        parts = []
        if "wheel_sha256" in asset:
            wheel = Path(tmp) / "detector.whl"
            curl(asset["url"], wheel, asset["wheel_bytes"])
            if digest(wheel) != asset["wheel_sha256"]:
                raise ValueError("Wrong NudeNet wheel")
            with zipfile.ZipFile(wheel) as archive:
                info = archive.getinfo(asset["member"])
                if info.file_size != asset["bytes"]:
                    raise ValueError("Wrong ONNX file size")
                with archive.open(info) as src, staged.open("wb") as out:
                    shutil.copyfileobj(src, out)
        elif asset.get("method") == "deflate" or asset["bytes"] > CHUNK_SIZE:
            parts = fetch_chunks(asset, target, Path(tmp), workers)
        else:
            curl(asset["url"], staged, asset["bytes"])
        try:
            if parts:
                assemble(asset, parts, staged)
            if staged.stat().st_size != asset["bytes"] or digest(staged) != asset["sha256"]:
                raise ValueError(f"Unexpected contents for {target}")
        except (ValueError, zlib.error):
            discard_chunks(parts)
            raise
        # Never replace an existing input, even if a second process created it.
        try:
            os.link(staged, target)
        finally:
            discard_chunks(parts)


def selected_assets(manifest, concept, prompts_only=False):
    """Use the same file list for downloads, previews and pre-run checks."""
    profiles = PROFILES if concept == "all" else (concept,)
    for name in profiles:
        yield manifest[name]["prompts"]
    if prompts_only:
        return

    base = manifest["base"]
    url = f"https://huggingface.co/{base['repository']}/resolve/{base['revision']}"
    for filename, sha256 in base["sha256"].items():
        yield {
            "path": str(Path(base["root"]) / filename),
            "url": f"{url}/{filename}",
            "bytes": base["bytes"][filename],
            "sha256": sha256,
        }
    for name in profiles:
        for key, asset in manifest[name].items():
            if key != "prompts":
                yield asset


def required_files(manifest, concept, prompts_only=False):
    return {a["path"]: a["sha256"] for a in selected_assets(manifest, concept, prompts_only)}


def verify_assets(manifest, concept, *, fetch=False, prompts_only=False, root=ROOT, workers=4):
    assets = list(selected_assets(manifest, concept, prompts_only))
    missing = []
    # Check existing inputs before spending any bandwidth on new files.
    for asset in assets:
        file = root / asset["path"]
        if file.is_file():
            if digest(file) != asset["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {file}. Existing files are never replaced.")
        elif file.exists() or file.is_symlink():
            raise ValueError(f"Expected a regular file at {file}")
        else:
            missing.append(asset)
    if missing and not fetch:
        raise FileNotFoundError(
            f"Missing {len(missing)} input(s), including {missing[0]['path']}. "
            f"Run python3 src/execs/prepare_assets.py {concept}"
        )
    for asset in missing:
        print(f"Fetching {asset['path']}", flush=True)
        download(asset, root / asset["path"], workers=workers)
    return {a["path"]: a["sha256"] for a in assets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("concept", choices=(*PROFILES, "all"), help="all shares one SD 1.4 download")
    parser.add_argument("--check", action="store_true", help="verify local files without downloading")
    parser.add_argument("--prompts-only", action="store_true", help="only handle the bundled CSV files")
    parser.add_argument(
        "--workers",
        type=int,
        choices=range(1, 9),
        default=4,
        help="concurrent byte ranges for large files (default 4)",
    )
    args = parser.parse_args()
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        files = verify_assets(
            manifest,
            args.concept,
            fetch=not args.check,
            prompts_only=args.prompts_only,
            workers=args.workers,
        )
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Run the same command to reuse completed downloads.\n")
    except (OSError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile, zlib.error) as exc:
        parser.exit(1, f"Asset check failed. {exc}\n")
    print(f"Verified {len(files)} input files for {args.concept}.")


if __name__ == "__main__":
    main()
