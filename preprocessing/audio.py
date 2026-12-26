"""Read PCM and IEEE-float RIFF/WAVE metadata without loading samples."""
from pathlib import Path
import struct


def read_wav_header(path):
    path = Path(path)
    size = path.stat().st_size
    fmt = None
    data_bytes = 0
    with path.open("rb") as handle:
        header = handle.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError(f"Expected RIFF/WAVE: {path}")
        while handle.tell() + 8 <= size:
            chunk, length = struct.unpack("<4sI", handle.read(8))
            end = handle.tell() + length
            if end > size:
                raise ValueError(f"Truncated WAV chunk: {path}")
            if chunk == b"fmt ":
                if length < 16:
                    raise ValueError("Invalid WAV format header")
                values = handle.read(min(length, 40))
                tag, channels, rate, byte_rate, align, bits = struct.unpack("<HHIIHH", values[:16])
                if tag == 0xFFFE and len(values) >= 40:
                    tag = struct.unpack("<H", values[24:26])[0]
                if tag not in (1, 3) or not channels or not rate or not align:
                    raise ValueError(f"Unsupported WAV format: {tag}")
                if align != channels * ((bits + 7) // 8) or byte_rate != rate * align:
                    raise ValueError("Inconsistent WAV block alignment")
                fmt = {"sample_rate": rate, "channels": channels, "block_align": align,
                       "bits_per_sample": bits, "format": "pcm" if tag == 1 else "ieee_float"}
            elif chunk == b"data":
                data_bytes += length
            handle.seek(end + length % 2)
    if fmt is None or not data_bytes or data_bytes % fmt["block_align"]:
        raise ValueError(f"Invalid/missing WAV sample data: {path}")
    fmt["samples"] = data_bytes // fmt["block_align"]
    fmt["duration_seconds"] = fmt["samples"] / fmt["sample_rate"]
    return fmt
