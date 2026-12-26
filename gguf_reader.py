"""Minimal GGUF reader. Parses the header only; tensor data is memory-mapped.

File layout, in order (little-endian):
  magic "GGUF" | version u32 | tensor count u64 | metadata count u64
  metadata:    key, value type, value              (repeated)
  tensor list: name, n_dims, dims, type, offset    (repeated)
  padding up to `general.alignment`
  tensor data (each offset is relative to the start of this section)

Usage: python gguf_reader.py model.gguf        prints metadata and tensors
"""
import mmap
import struct
import sys
from dataclasses import dataclass
from math import prod

# GGUF metadata value types -> struct format. 8 = string, 9 = array.
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}

# ggml tensor type -> (name, values per block, bytes per block)
TENSOR_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),      # one f16 scale + 32 four-bit values
    8: ("Q8_0", 32, 34),      # one f16 scale + 32 int8 values
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    26: ("I32", 1, 4), 30: ("BF16", 1, 2),
}


@dataclass
class Tensor:
    name: str
    dims: tuple    # ggml order: dims[0] is the contiguous (fastest) axis
    type: str
    offset: int    # absolute position in the file
    nbytes: int

    @property
    def shape(self):
        """NumPy order: (rows, columns), the reverse of ggml order."""
        return self.dims[::-1]

    @property
    def params(self):
        return prod(self.dims)


class GGUF:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        if self.buf[:4] != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        self.pos = 4
        self.version = self._scalar("I")
        if self.version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {self.version}")
        n_tensors, n_meta = self._scalar("Q"), self._scalar("Q")

        self.meta = {}
        for _ in range(n_meta):
            key = self._string()
            self.meta[key] = self._value(self._scalar("I"))

        raw = []
        for _ in range(n_tensors):
            name = self._string()
            n_dims = self._scalar("I")
            dims = tuple(self._scalar("Q") for _ in range(n_dims))
            raw.append((name, dims, self._scalar("I"), self._scalar("Q")))

        align = self.meta.get("general.alignment", 32)
        self.data_start = (self.pos + align - 1) // align * align

        self.tensors = {}
        for name, dims, type_id, offset in raw:
            type_name, block, block_bytes = TENSOR_TYPES[type_id]
            if dims[0] % block:
                raise ValueError(f"{name}: row of {dims[0]} is not whole blocks")
            nbytes = prod(dims) // block * block_bytes
            self.tensors[name] = Tensor(name, dims, type_name,
                                        self.data_start + offset, nbytes)

    def data(self, name):
        """Raw bytes of one tensor, without copying."""
        t = self.tensors[name]
        return memoryview(self.buf)[t.offset:t.offset + t.nbytes]

    def _scalar(self, fmt):
        value, = struct.unpack_from("<" + fmt, self.buf, self.pos)
        self.pos += struct.calcsize("<" + fmt)
        return value

    def _string(self):
        n = self._scalar("Q")
        s = self.buf[self.pos:self.pos + n].decode("utf-8", "replace")
        self.pos += n
        return s

    def _value(self, type_id):
        if type_id == 8:
            return self._string()
        if type_id == 9:
            item, n = self._scalar("I"), self._scalar("Q")
            return [self._value(item) for _ in range(n)]
        return self._scalar(SCALARS[type_id])


if __name__ == "__main__":
    g = GGUF(sys.argv[1])
    print(f"GGUF v{g.version}, {len(g.meta)} metadata keys, {len(g.tensors)} tensors")
    for k, v in g.meta.items():
        if isinstance(v, list) and len(v) > 40:
            v = f"[{len(v)} items] {v[:4]}..."
        elif isinstance(v, str) and len(v) > 100:
            v = repr(v[:100]) + "..."
        print(f"  {k} = {v}")
    for t in g.tensors.values():
        print(f"{t.name:36} {t.type:5} {str(t.shape):18} {t.nbytes:>12,} bytes")
