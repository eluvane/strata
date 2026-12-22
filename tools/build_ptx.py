"""Rebuild the checked-in kernel with NVRTC 12.9. No GPU is required."""

import argparse
import ctypes as c
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples/kernels/queries.cu"


def compile_ptx(library):
    nv = c.CDLL(library)
    program = c.c_void_p()
    status = nv.nvrtcCreateProgram(
        c.byref(program), SOURCE.read_bytes(), SOURCE.name.encode(), 0, None, None
    )
    if status:
        raise RuntimeError(f"nvrtcCreateProgram failed ({status})")

    def get(kind):
        size = c.c_size_t()
        if getattr(nv, "nvrtcGet" + kind + "Size")(program, c.byref(size)):
            raise RuntimeError(f"cannot get {kind} size")
        result = c.create_string_buffer(size.value)
        if getattr(nv, "nvrtcGet" + kind)(program, result):
            raise RuntimeError(f"cannot get {kind}")
        return result.value

    try:
        options = (c.c_char_p * 2)(b"--gpu-architecture=compute_60", b"--std=c++14")
        status = nv.nvrtcCompileProgram(program, len(options), options)
        if status:
            raise RuntimeError(get("ProgramLog").decode())
        return get("PTX").replace(b"\r\n", b"\n")
    finally:
        nv.nvrtcDestroyProgram(c.byref(program))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvrtc", default="libnvrtc.so.12")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ptx = compile_ptx(args.nvrtc)
    output = SOURCE.with_suffix(".ptx")
    if args.check:
        if ptx != output.read_bytes():
            raise SystemExit("PTX does not match the compiled source")
    else:
        output.write_bytes(ptx)
    print(f"Verified {len(ptx)} PTX bytes" if args.check else f"Wrote {output}")
