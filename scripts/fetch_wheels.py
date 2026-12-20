"""Download the files listed in a pip installation report, resuming interrupted downloads.

pip cannot resume a download, so on a slow or unstable connection a large wheel such as
torch (~900 MB, plus several GB of CUDA libraries) may never finish. This script fetches
each file with HTTP range requests, retrying and resuming until its sha256 matches.

Usage:
  pip install --dry-run --report report.json <requirements>
  python fetch_wheels.py report.json <dest-dir>
  pip install --no-index --find-links <dest-dir> <requirements>

Standard library only, so it runs in a fresh virtual environment.
"""
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

CHUNK = 1 << 20
ATTEMPTS = 50
TIMEOUT = 60          # seconds without data before a read gives up (then resumes)
REPORT_EVERY = 100    # MB between progress lines


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def expected_sha256(download_info):
    archive = download_info.get("archive_info", {})
    if "sha256" in archive.get("hashes", {}):
        return archive["hashes"]["sha256"]
    algo, _, digest = archive.get("hash", "").partition("=")  # older report format
    return digest if algo == "sha256" else None


def fetch(url, dest, expected):
    if os.path.exists(dest) and (expected is None or sha256(dest) == expected):
        print(f"{os.path.basename(dest)}: already downloaded")
        return
    part = dest + ".part"
    for attempt in range(1, ATTEMPTS + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers),
                                        timeout=TIMEOUT) as r:
                if have and r.status != 206:  # server ignored the range: start over
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                print(f"{os.path.basename(dest)}: {total / 1e6:.0f} MB"
                      + (f", resuming at {have / 1e6:.0f} MB" if have else ""), flush=True)
                next_report = have + REPORT_EVERY * 1e6
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        block = r.read(CHUNK)
                        if not block:
                            break
                        f.write(block)
                        have += len(block)
                        if have >= next_report:
                            print(f"  {have / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
                            next_report += REPORT_EVERY * 1e6
        except urllib.error.HTTPError as e:
            if e.code != 416:  # 416: nothing left to fetch, the checksum below decides
                print(f"  HTTP {e.code}; retrying ({attempt}/{ATTEMPTS})", flush=True)
                time.sleep(5)
                continue
        except (OSError, http.client.HTTPException) as e:  # timeouts, resets, truncated reads
            print(f"  {e!r}; resuming ({attempt}/{ATTEMPTS})", flush=True)
            time.sleep(5)
            continue
        if expected is None or sha256(part) == expected:
            os.replace(part, dest)
            return
        print("  checksum mismatch, starting over", flush=True)
        os.remove(part)
    raise SystemExit(f"giving up on {url} after {ATTEMPTS} attempts")


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    report, dest_dir = sys.argv[1:]
    os.makedirs(dest_dir, exist_ok=True)
    items = json.load(open(report))["install"]
    print(f"{len(items)} files to fetch")
    for item in items:
        info = item["download_info"]
        url = info["url"]
        name = urllib.parse.unquote(os.path.basename(urllib.parse.urlparse(url).path))
        fetch(url, os.path.join(dest_dir, name), expected_sha256(info))


if __name__ == "__main__":
    main()
