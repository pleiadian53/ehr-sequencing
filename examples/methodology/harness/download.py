"""
Downloading public files: single files over HTTPS, and many small files in parallel from a public S3 bucket.

PhysioNet's 2019 challenge publishes about 40,000 small files with no archive, and its open-data mirror on
Amazon S3 (bucket ``physionet-open``) can be listed and read anonymously over HTTPS, so no AWS client is needed.
Downloads skip files that already exist with the expected size, so an interrupted run can simply be repeated.
"""

from __future__ import annotations

import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

S3_NAMESPACE = '{http://s3.amazonaws.com/doc/2006-03-01/}'
USER_AGENT = 'methodology-harness/1.0'


@dataclass(frozen=True)
class RemoteFile:
    """One file to fetch: where it is, where it goes, and its size in bytes if known."""

    url: str
    destination: Path
    size: Optional[int] = None


def http_get(url: str, destination: Path, retries: int = 6, timeout: float = 60.0) -> Path:
    """Fetch ``url`` into ``destination`` (written to a temporary name first), retrying with backoff up to 30 s."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + '.part')
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response, open(partial, 'wb') as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            partial.replace(destination)
            return destination
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 30))
    return destination


def s3_list(bucket: str, prefix: str) -> List[tuple[str, int]]:
    """All (key, size) pairs under ``prefix`` in a public bucket, following the listing's continuation tokens."""
    items: List[tuple[str, int]] = []
    token = None
    while True:
        query = {'list-type': '2', 'prefix': prefix, 'max-keys': '1000'}
        if token:
            query['continuation-token'] = token
        url = f'https://{bucket}.s3.amazonaws.com/?{urllib.parse.urlencode(query)}'
        request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            root = ET.fromstring(response.read())
        for content in root.iter(f'{S3_NAMESPACE}Contents'):
            items.append((content.find(f'{S3_NAMESPACE}Key').text, int(content.find(f'{S3_NAMESPACE}Size').text)))
        truncated = root.find(f'{S3_NAMESPACE}IsTruncated')
        if truncated is None or truncated.text != 'true':
            return items
        token = root.find(f'{S3_NAMESPACE}NextContinuationToken').text


def download_many(files: Iterable[RemoteFile], workers: int = 32, progress_every: int = 2000,
                  sweeps: int = 3) -> int:
    """
    Fetch every file not already present with the expected size; returns how many were fetched.

    A file that still fails after its own retries does not stop the others: failures are collected and tried
    again in up to ``sweeps`` passes, and an error is raised only if some files are still missing at the end.
    """
    todo = [f for f in files
            if not (f.destination.exists() and (f.size is None or f.destination.stat().st_size == f.size))]
    fetched = 0
    for sweep in range(sweeps):
        if not todo:
            break
        if sweep:
            print(f'  retrying {len(todo):,} failed files (pass {sweep + 1} of {sweeps})', flush=True)
            time.sleep(10)
        failed = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(http_get, f.url, f.destination): f for f in todo}
            for done, future in enumerate(as_completed(futures), start=1):
                if future.exception() is not None:
                    failed.append(futures[future])
                else:
                    fetched += 1
                if progress_every and done % progress_every == 0:
                    print(f'  fetched {done:,} of {len(todo):,}', flush=True)
        todo = failed
    if todo:
        raise RuntimeError(f'{len(todo)} files could not be fetched, for example {todo[0].url}; run again to resume')
    return fetched


def s3_mirror(bucket: str, prefix: str, destination: Path, strip_prefix: str = '', workers: int = 32) -> int:
    """Copy every object under ``prefix`` into ``destination``, keeping the path below ``strip_prefix``."""
    files = []
    for key, size in s3_list(bucket, prefix):
        if key.endswith('/'):
            continue
        relative = key[len(strip_prefix):] if strip_prefix and key.startswith(strip_prefix) else key
        files.append(RemoteFile(f'https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(key)}',
                                destination / relative, size))
    return download_many(files, workers=workers)
