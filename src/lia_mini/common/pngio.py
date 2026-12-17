"""Minimal PNG writer (zlib + struct only). Works without Pillow."""
import struct
import zlib

import numpy as np


def _chunk(tag, data):
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def png_bytes(rgb):
    """Encode an (H, W, 3) uint8 array as a PNG file."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
        raise ValueError("expected an (H, W, 3|4) uint8 array")
    h, w, c = rgb.shape
    # Sub filter (type 1) compresses smooth gradients far better than none.
    filtered = np.empty((h, w * c + 1), dtype=np.uint8)
    filtered[:, 0] = 1
    flat = rgb.reshape(h, w * c).astype(np.int16)
    sub = flat.copy()
    sub[:, c:] = flat[:, c:] - flat[:, :-c]
    filtered[:, 1:] = (sub & 255).astype(np.uint8)
    header = struct.pack(">IIBBBBB", w, h, 8, 2 if c == 3 else 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(filtered.tobytes(), 6)) + _chunk(b"IEND", b""))


def write_png(path, rgb):
    with open(path, "wb") as f:
        f.write(png_bytes(rgb))
    return path


def read_png(path):
    """Read back PNGs written by write_png (8-bit RGB, filters 0-4)."""
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, w, h = 8, b"", 0, 0
    c = 3
    while pos < len(data):
        n, = struct.unpack(">I", data[pos:pos + 4])
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + n]
        if tag == b"IHDR":
            w, h, _, ct = struct.unpack(">IIBB", body[:10])
            c = 3 if ct == 2 else 4
        elif tag == b"IDAT":
            idat += body
        pos += 12 + n
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(h, w * c + 1)
    out = np.zeros((h, w * c), dtype=np.int32)
    for y in range(h):
        f, line = raw[y, 0], raw[y, 1:].astype(np.int32)
        prev = out[y - 1] if y else np.zeros(w * c, dtype=np.int32)
        if f == 0:
            out[y] = line
        elif f == 1:
            for x in range(w * c):
                out[y, x] = (line[x] + (out[y, x - c] if x >= c else 0)) & 255
        elif f == 2:
            out[y] = (line + prev) & 255
        else:
            raise ValueError("unsupported PNG filter")
    return out.astype(np.uint8).reshape(h, w, c)
