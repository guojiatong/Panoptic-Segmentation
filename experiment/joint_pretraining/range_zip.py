"""Bounded public HTTP-range ZIP reads and crash-recoverable raw ZIP appends."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import threading
import time
import zipfile
import zlib

import requests

_local = threading.local()


def session():
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    with staged.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    staged.replace(path)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2) + "\n").encode())


def head(url):
    for attempt in range(5):
        try:
            response = session().head(url, timeout=(20, 90), allow_redirects=True)
            if response.status_code in (401, 403):
                raise PermissionError(f"Dataset access authorization required: {url}")
            response.raise_for_status()
            return int(response.headers["Content-Length"]), response.headers.get("ETag")
        except PermissionError:
            raise
        except (requests.RequestException, KeyError):
            if attempt == 4:
                raise
            time.sleep(min(15, 2 ** attempt))


def byte_range(url, start, length):
    if not 0 <= length <= 64 * 1024 * 1024:
        raise ValueError(f"Refusing oversized range read: {length}")
    if length == 0:
        return b""
    end = start + length - 1
    for attempt in range(5):
        try:
            with session().get(url, headers={"Range": f"bytes={start}-{end}"},
                               timeout=(20, 120), stream=True) as response:
                if response.status_code in (401, 403):
                    raise PermissionError(f"Dataset access authorization required: {url}")
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError(f"Server did not honor range request: {url}")
                if not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                    raise RuntimeError("Unexpected Content-Range")
                data = response.raw.read(length + 1)
                if len(data) != length:
                    raise IOError(f"Incomplete range: {len(data)} of {length}")
                return data
        except (PermissionError, RuntimeError):
            raise
        except (requests.RequestException, IOError):
            if attempt == 4:
                raise
            time.sleep(min(15, 2 ** attempt))


class RemoteFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence == 0:
            self.position = offset
        elif whence == 1:
            self.position += offset
        elif whence == 2:
            self.position = self.size + offset
        else:
            raise ValueError(whence)
        return self.position

    def read(self, size=-1):
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        data = byte_range(self.url, self.position, size)
        self.position += len(data)
        return data


def zip_index(url, cache_directory):
    cache = Path(cache_directory) / (hashlib.sha256(url.encode()).hexdigest()[:20] + ".json.gz")
    size, etag = head(url)
    if cache.is_file():
        with gzip.open(cache, "rt") as stream:
            index = json.load(stream)
        if index["url"] == url and index["size"] == size and index["etag"] == etag:
            return index
    with zipfile.ZipFile(RemoteFile(url, size)) as archive:
        members = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            if info.flag_bits & 1:
                raise RuntimeError("Encrypted source archive is unsupported")
            members[info.filename] = {
                "offset": info.header_offset, "compressed": info.compress_size,
                "size": info.file_size, "crc": info.CRC, "method": info.compress_type,
                "date": list(info.date_time),
            }
    index = {"url": url, "size": size, "etag": etag, "members": members}
    atomic_bytes(cache, gzip.compress(json.dumps(index, separators=(",", ":")).encode(), compresslevel=3))
    return index


def fetch_compressed(url, name, info):
    header = byte_range(url, info["offset"], 30)
    values = struct.unpack("<4s5H3I2H", header)
    if values[0] != b"PK\x03\x04" or values[3] != info["method"] or values[2] & 1:
        raise RuntimeError(f"Invalid local ZIP header: {name}")
    name_length, extra_length = values[-2:]
    contents = byte_range(url, info["offset"] + 30,
                          name_length + extra_length + info["compressed"])
    filename = contents[:name_length].decode("utf-8" if values[2] & 0x800 else "cp437")
    if filename != name:
        raise RuntimeError(f"Source ZIP filename mismatch: {filename} != {name}")
    payload = contents[name_length + extra_length:]
    if info["method"] == zipfile.ZIP_DEFLATED:
        decoded = zlib.decompress(payload, -15)
    elif info["method"] == zipfile.ZIP_STORED:
        decoded = payload
    else:
        raise RuntimeError(f"Unsupported ZIP compression: {info['method']}")
    if len(decoded) != info["size"] or (zlib.crc32(decoded) & 0xffffffff) != info["crc"]:
        raise RuntimeError(f"Source CRC/size mismatch: {name}")
    return payload


def fetch_decoded(index, name):
    info = index["members"][name]
    payload = fetch_compressed(index["url"], name, info)
    return zlib.decompress(payload, -15) if info["method"] == zipfile.ZIP_DEFLATED else payload


def download_small(url, destination, maximum_bytes=16 * 1024 * 1024):
    destination = Path(destination)
    size, etag = head(url)
    if size > maximum_bytes:
        raise RuntimeError(f"Not a small metadata archive: {size}")
    if destination.is_file() and destination.stat().st_size == size:
        with zipfile.ZipFile(destination) as archive:
            if archive.testzip() is not None:
                raise RuntimeError(f"Invalid cached metadata ZIP: {destination}")
        return
    data = byte_range(url, 0, size)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if archive.testzip() is not None:
            raise RuntimeError(f"Invalid metadata ZIP: {url}")
    atomic_bytes(destination, data)


class RawZipWriter:
    """Retain original compressed payloads; roll back an interrupted append batch."""
    def __init__(self, path):
        self.path = Path(path)
        self.journal = self.path.with_suffix(".transaction.json")
        self.backup = self.path.with_suffix(".transaction.central")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.journal.exists():
            state = json.loads(self.journal.read_text())
            central = self.backup.read_bytes()
            with self.path.open("r+b") as stream:
                stream.seek(state["start_dir"])
                stream.write(central)
                stream.truncate(state["size"])
                stream.flush()
                os.fsync(stream.fileno())
            self.journal.unlink()
            self.backup.unlink()
        if not self.path.exists():
            with zipfile.ZipFile(self.path, "w", allowZip64=True):
                pass
        with zipfile.ZipFile(self.path) as archive:
            self.existing = {info.filename: (info.CRC, info.file_size) for info in archive.infolist()}

    def append(self, entries):
        with zipfile.ZipFile(self.path) as previous:
            start_dir = previous.start_dir
        size = self.path.stat().st_size
        with self.path.open("rb") as stream:
            stream.seek(start_dir)
            central = stream.read()
        atomic_bytes(self.backup, central)
        atomic_json(self.journal, {"start_dir": start_dir, "size": size})
        with zipfile.ZipFile(self.path, "a", allowZip64=True) as archive:
            for name, info, payload in entries:
                if name in self.existing:
                    raise RuntimeError(f"Duplicate subset member: {name}")
                member = zipfile.ZipInfo(name, tuple(info["date"]))
                member.compress_type = info["method"]
                member.CRC, member.file_size, member.compress_size = info["crc"], info["size"], len(payload)
                member.external_attr = 0o100644 << 16
                member.flag_bits = 0
                archive.fp.seek(archive.start_dir)
                member.header_offset = archive.fp.tell()
                archive._writecheck(member)
                archive.fp.write(member.FileHeader(zip64=member.file_size > zipfile.ZIP64_LIMIT))
                archive.fp.write(payload)
                archive.start_dir = archive.fp.tell()
                archive.filelist.append(member)
                archive.NameToInfo[name] = member
                archive._didModify = True
                self.existing[name] = (member.CRC, member.file_size)
        with self.path.open("rb") as stream:
            os.fsync(stream.fileno())
        self.journal.unlink()
        self.backup.unlink()
