"""Explicit official-portal download or streaming local checksum, no database bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlparse
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--url", help="Optional explicit public HTTPS URL on hitran.org; account downloads use the portal")
    parser.add_argument("--expected-sha256", help="An explicitly sourced checksum; not automatically an official checksum")
    parser.add_argument("--checksum-source", default="caller supplied; authenticity not verified")
    parser.add_argument("--budget-seconds", type=float, default=600.)
    args = parser.parse_args()
    if not 0. < args.budget_seconds <= 600.:
        parser.error("This bounded helper permits at most 600 seconds")
    begun = time.monotonic()
    if args.url:
        parsed = urlparse(args.url)
        if parsed.scheme != "https" or parsed.hostname not in ("hitran.org", "www.hitran.org") or parsed.username or parsed.password:
            parser.error("Download requires an explicit public HTTPS HITRAN URL without credentials")
        target = args.path.resolve()
        partial = target.with_name(target.name+".part")
        if target.exists() or partial.exists():
            raise FileExistsError("Refusing to replace an existing source or partial download")
        target.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(args.url, timeout=30) as response, partial.open("xb") as stream:
            if urlparse(response.url).hostname not in ("hitran.org", "www.hitran.org"):
                raise ValueError("Download redirected outside the declared official portal")
            while True:
                if time.monotonic()-begun > args.budget_seconds:
                    raise TimeoutError("Download budget expired; incomplete .part file retained")
                block = response.read(1024*1024)
                if not block:
                    break
                stream.write(block)
        partial.rename(target)
    source = args.path.resolve()
    stat = source.stat()
    digest, size = hashlib.sha256(), 0
    with source.open("rb") as stream:
        while True:
            if time.monotonic()-begun > args.budget_seconds:
                raise TimeoutError("Checksum budget expired; no complete identity reported")
            block = stream.read(1024*1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    final = source.stat()
    if size != stat.st_size or (stat.st_size, stat.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
        raise RuntimeError("Source changed during checksum")
    actual = digest.hexdigest()
    if args.expected_sha256 and actual != args.expected_sha256.lower():
        raise ValueError("SHA-256 differs from the declared expected checksum")
    print(json.dumps(dict(path=str(source), bytes=size, sha256=actual,
        expected_sha256=args.expected_sha256, checksum_source=args.checksum_source,
        official_authenticity_verified=False, elapsed_s=time.monotonic()-begun,
        portals={"HITRAN":"https://hitran.org/lbl/", "HITEMP":"https://hitran.org/hitemp/"})))


if __name__ == "__main__":
    main()
