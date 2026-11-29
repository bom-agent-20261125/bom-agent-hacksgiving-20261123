"""Build or verify the self-contained deliverable bundle.

Every name, path, filter and compression knob comes from ``config.yaml``
(``deliverable`` section). Zip entry timestamps reuse the fixed PDF
timestamp, so rebuilding from identical sources gives identical bytes.

Usage::

    python code/make_deliverable.py            # build dist/*.zip + checksums
    python code/make_deliverable.py --check    # verify bundle against sources
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from datetime import datetime
from pathlib import Path

# Allow invocation from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CFG, ROOT  # noqa: E402

D = CFG.deliverable
TEAM = str(CFG.team.id)
TOP_DIR = f"{D.archive_prefix}_{TEAM}"
ZIP_NAME = f"{D.archive_prefix}_{TEAM}_{D.archive_suffix}_{D.delivery_date}.zip"
DIST = ROOT / str(D.dist_dir)
ZIP_PATH = DIST / ZIP_NAME
MANIFEST = str(D.manifest_name)
CHECKSUM_PATH = DIST / str(D.checksum_name)
MANIFEST_MEMBER = f"{TOP_DIR}/{MANIFEST}"

COMPRESSIONS = {"deflate": zipfile.ZIP_DEFLATED, "stored": zipfile.ZIP_STORED}
CHUNK = int(D.read_chunk_bytes)


def _timestamp() -> tuple[int, int, int, int, int, int]:
    """Return the fixed UTC zip-entry timestamp declared in config.yaml."""
    raw = str(CFG.plot.pdf_creation_date).replace("Z", "+00:00")
    stamp = datetime.fromisoformat(raw)
    return (stamp.year, stamp.month, stamp.day,
            stamp.hour, stamp.minute, stamp.second)


def _excluded(rel: Path) -> bool:
    """True when a relative path must stay out of the bundle."""
    if any(part in set(D.exclude_dirs) for part in rel.parts):
        return True
    if rel.name in set(D.exclude_names):
        return True
    if rel.suffix.lower() in {str(s).lower() for s in D.exclude_suffixes}:
        return True
    return False


def collect() -> list[tuple[str, Path]]:
    """Collect (relative posix name, absolute path) pairs, sorted by name."""
    files: list[tuple[str, Path]] = []
    for candidate in ROOT.rglob("*"):
        if not candidate.is_file():
            continue
        rel = candidate.relative_to(ROOT)
        if _excluded(rel):
            continue
        files.append((rel.as_posix(), candidate))
    files.sort(key=lambda item: item[0])
    if not files:
        raise RuntimeError("no source files selected; check deliverable filters")
    return files


def _digest_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _digest_file(target: Path) -> str:
    h = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _manifest(files: list[tuple[str, Path]]) -> bytes:
    """Standard ``sha256sum -c`` layout, relative to the zip top-level dir."""
    lines = [f"{_digest_file(path)}  {name}" for name, path in files]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _member(name: str, stamp: tuple[int, int, int, int, int, int],
            compression: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(f"{TOP_DIR}/{name}", date_time=stamp)
    info.compress_type = compression
    info.create_system = 3
    info.external_attr = 0o644 << 16
    return info


def build() -> None:
    """Create a byte-reproducible zip, its manifest and its checksum file."""
    compression = COMPRESSIONS.get(str(D.compression))
    if compression is None:
        raise RuntimeError(f"unsupported compression: {D.compression}")
    level = int(D.compression_level)
    stamp = _timestamp()
    files = collect()

    DIST.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=compression,
                         compresslevel=level) as bundle:
        for name, path in files:
            info = _member(name, stamp, compression)
            with path.open("rb") as handle:
                bundle.writestr(info, handle.read(), compresslevel=level)
        info = _member(MANIFEST, stamp, compression)
        bundle.writestr(info, _manifest(files), compresslevel=level)

    payload = _digest_file(ZIP_PATH)
    CHECKSUM_PATH.write_text(
        f"{payload}  {D.dist_dir}/{ZIP_NAME}\n", encoding="utf-8", newline="\n"
    )
    print(f"[BUILD] {D.dist_dir}/{ZIP_NAME}")
    print(f"[BUILD] {len(files)} source files + {MANIFEST}; "
          f"{ZIP_PATH.stat().st_size} bytes")
    print(f"[BUILD] sha256 {payload}")
    print(f"[BUILD] checksum file: {D.dist_dir}/{D.checksum_name}")


def _parse_manifest(text: str, problems: list[str]) -> dict[str, str]:
    """Parse ``sha256sum -c`` style lines into a name -> digest mapping."""
    listed: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        if "  " not in line:
            problems.append(f"malformed manifest line: {line[:60]}")
            continue
        digest, name = line.split("  ", 1)
        listed[name.strip()] = digest.strip()
    return listed


def check_tree() -> int:
    """Verify an already-extracted bundle against its own MANIFEST.sha256."""
    manifest_path = ROOT / MANIFEST
    if not manifest_path.exists():
        print(f"[FAIL] bundle missing: {ZIP_PATH}")
        print(f"[FAIL] extracted manifest missing: {manifest_path}")
        return 1
    problems: list[str] = []
    listed = _parse_manifest(
        manifest_path.read_text(encoding="utf-8"), problems)
    actual = {name: _digest_file(path) for name, path in collect()}
    for name in sorted(set(listed) ^ set(actual)):
        problems.append(f"file set mismatch: {name}")
    for name, digest in listed.items():
        if name in actual and digest != actual[name]:
            problems.append(f"hash mismatch: {name}")
    if problems:
        for issue in problems[:20]:
            print(f"[FAIL] {issue}")
        print(f"[CHECK] {len(problems)} problem(s)")
        return 1
    print(f"[CHECK] OK: {len(actual)} extracted files match {MANIFEST}")
    return 0


def check() -> int:
    """Verify every zip member and manifest line against the working tree.

    A git checkout is compared strictly (extra local files are an error).
    A plain mirror without ``.git`` may keep extra legacy files, but every
    bundled file must still match its local copy byte-for-byte.
    """
    if not ZIP_PATH.exists():
        return check_tree()
    strict = (ROOT / ".git").is_dir()
    expected = {name: _digest_file(path) for name, path in collect()}
    problems: list[str] = []

    with zipfile.ZipFile(ZIP_PATH, "r") as bundle:
        members = set(bundle.namelist())
        listed: dict[str, str] = {}
        if MANIFEST_MEMBER in members:
            listed = _parse_manifest(
                bundle.read(MANIFEST_MEMBER).decode("utf-8"), problems)
        else:
            problems.append(f"missing member {MANIFEST_MEMBER}")

        wanted = {f"{TOP_DIR}/{name}" for name in listed} | {MANIFEST_MEMBER}
        if strict:
            wanted |= {f"{TOP_DIR}/{name}" for name in expected}
            for name in sorted(set(expected) - set(listed)):
                problems.append(f"local file missing from bundle: {name}")
        for name in sorted(set(listed) - set(expected)):
            problems.append(f"bundled file missing locally: {name}")
        for extra in sorted(members - wanted):
            problems.append(f"unexpected member {extra}")
        for missing in sorted(wanted - members):
            problems.append(f"missing member {missing}")

        for name, digest in listed.items():
            if name in expected and digest != expected[name]:
                problems.append(f"manifest mismatch (hash): {name}")

        for name, digest in expected.items():
            member = f"{TOP_DIR}/{name}"
            if member in members and _digest_bytes(bundle.read(member)) != digest:
                problems.append(f"zip content mismatch: {name}")

    if CHECKSUM_PATH.exists():
        lines = [ln for ln in CHECKSUM_PATH.read_text(
            encoding="utf-8").splitlines() if ln.strip()]
        actual = _digest_file(ZIP_PATH)
        if not any(ln.startswith(actual) and ln.endswith(
                f"{D.dist_dir}/{ZIP_NAME}") for ln in lines):
            problems.append(f"{D.checksum_name} does not match the bundle")

    if problems:
        for issue in problems[:20]:
            print(f"[FAIL] {issue}")
        print(f"[CHECK] {len(problems)} problem(s)")
        return 1
    mode = "strict" if strict else "mirror, extra local files ignored"
    print(f"[CHECK] OK ({mode}): {len(listed)} files verified byte-for-byte "
          f"against {D.dist_dir}/{ZIP_NAME}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="verify the existing bundle instead of rebuilding")
    args = parser.parse_args()
    if args.check:
        return check()
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
