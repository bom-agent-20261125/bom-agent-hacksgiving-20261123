# Content hash and timestamp record

| Field | Value |
|---|---|
| Generated (UTC) | 2026-11-29T13:42:03Z |
| Generated (local) | 2026-11-29T21:42:03+08:00 |
| Files covered | 133 submission files (this manifest and TIMESTAMP.md are excluded) |
| Manifest file | MANIFEST_SHA256.txt, 12,818 bytes, LF newlines |
| Digest of manifest | e050ec1e51951ffe0aede3aeb3965ac1b771bb16311eaa0aaafcb4f6f6066f70 |

## Manifest format

One line per file, sorted by path:

    <sha256 hex>  <path relative to repository root>

## How to verify

Linux / macOS / Git Bash:

    sha256sum -c MANIFEST_SHA256.txt

Windows PowerShell:

    Get-Content MANIFEST_SHA256.txt | ForEach-Object {
      if ($_ -match '^([0-9a-f]{64})\s+(.+)$') {
        $h = $matches[1]; $p = $matches[2]
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToLower() -ne $h) { "FAIL $p" }
      }
    }

A silent run means every file matches. Then confirm the manifest itself:

    sha256sum MANIFEST_SHA256.txt    # must equal the digest above

## What this proves, and what it does not

- The manifest binds 133 files to a single digest, so any later edit is detectable.
- The git tag records this state at one point in the history; the tag message repeats the digest.
- Caveat: a local timestamp can be set freely on the machine that creates it. Server-side times
  (the push time recorded by the hosting provider) are set by the host, not by this machine.
- For an independently witnessed time, the manifest digest is timestamped by an RFC 3161
  time-stamp authority, whose signed reply is attached to the release.
