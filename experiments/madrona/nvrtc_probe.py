"""CPU-only NVRTC regression for the pinned Madrona CUDA 12.8 toolchain.

No CUDA context/driver/device required. Compile the atomic witness which
failed in CUDA 12.6, then the actual pinned engine/application translation
units using CMake-generated flags and Madrona's unmodified fast/LTO passes.
Only a physical GPU run can prove the dynamically generated megakernel
loads and simulates correctly.
"""
import argparse
import ctypes as C
import json
from pathlib import Path
import shlex
import time

# NVIDIA/cccl#2440 describes the atomic_ref + device-debug regression.
WITNESS = b"""#include <cuda/atomic>
extern "C" __global__ void atomic_witness(int *data, int *out) {
    cuda::atomic_ref<int> a(*data);
    *out = a.fetch_add(1);
}
"""
ARCH = "sm_89"
FAST = ["-G"]
LTO = ["-dopt=on", "--extra-device-vectorization", "-lineinfo", "-dlto"]
INIT_PREFIXES = [
    ".entry _ZN7madrona5mwGPU12entryKernels7initECS",
    ".entry _ZN7madrona5mwGPU12entryKernels10initWorlds",
    ".entry _ZN7madrona5mwGPU12entryKernels9initTasks",
]
ENTRY_PREFIX = ".weak .func _ZN7madrona5mwGPU9userEntry"


def macro_values(commands, suffix, macro, allow_empty=False):
    """Read CMake's actual target definition, not an approximate flag list."""
    matches = [e for e in commands if e["file"].endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one compile command for {suffix}")
    args = matches[0].get("arguments") or shlex.split(matches[0]["command"])
    prefix = "-D" + macro + "="
    values = [arg[len(prefix):] for arg in args if arg.startswith(prefix)]
    if len(values) != 1:
        raise RuntimeError(f"missing/duplicate macro {macro}")
    raw = values[0].strip().rstrip(",").strip()
    if not raw and allow_empty:
        return []
    parsed = json.loads("[" + raw + "]")
    if not parsed or not all(isinstance(v, str) for v in parsed):
        raise RuntimeError(f"invalid macro {macro}")
    return parsed


class NVRTC:
    def __init__(self, path):
        self.lib = C.CDLL(str(path))
        self.lib.nvrtcCreateProgram.argtypes = [C.POINTER(C.c_void_p), C.c_char_p,
            C.c_char_p, C.c_int, C.c_void_p, C.c_void_p]
        self.lib.nvrtcCompileProgram.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_char_p)]
        self.lib.nvrtcDestroyProgram.argtypes = [C.POINTER(C.c_void_p)]
        major, minor = C.c_int(), C.c_int()
        self.require(self.lib.nvrtcVersion(C.byref(major), C.byref(minor)), "nvrtcVersion")
        self.version = (major.value, minor.value)

    @staticmethod
    def require(rc, operation):
        if rc != 0:
            raise RuntimeError(f"{operation}: rc={rc}")

    def compile(self, source, name, flags, lto=False):
        program = C.c_void_p()
        self.require(self.lib.nvrtcCreateProgram(C.byref(program), source, name.encode(),
            0, None, None), "nvrtcCreateProgram")
        try:
            args = (C.c_char_p * len(flags))(*[s.encode() for s in flags])
            start = time.monotonic()
            rc = self.lib.nvrtcCompileProgram(program, len(args), args)
            size = C.c_size_t()
            self.require(self.lib.nvrtcGetProgramLogSize(program, C.byref(size)), "log size")
            log = C.create_string_buffer(size.value)
            self.require(self.lib.nvrtcGetProgramLog(program, log), "log")
            if rc:
                print(log.value.decode(errors="replace"), flush=True)
                raise RuntimeError(f"NVRTC compilation failed: {name}, rc={rc}")
            stem = "LTOIR" if lto else "PTX"
            self.require(getattr(self.lib, f"nvrtcGet{stem}Size")(program, C.byref(size)), stem + " size")
            if not size.value:
                raise RuntimeError("empty compiler output")
            data = C.create_string_buffer(size.value)
            self.require(getattr(self.lib, f"nvrtcGet{stem}")(program, data), stem)
            print(f"{Path(name).name}: {stem} {size.value} bytes ({time.monotonic()-start:.2f}s)", flush=True)
            return data.raw
        finally:
            self.require(self.lib.nvrtcDestroyProgram(C.byref(program)), "nvrtcDestroyProgram")


def link_witness(path, data):
    """Link the optimized atomic witness to cubin, no device required."""
    dll = C.CDLL(str(path))
    major, minor = C.c_uint(), C.c_uint()
    NVRTC.require(dll.nvJitLinkVersion(C.byref(major), C.byref(minor)), "nvJitLinkVersion")
    if (major.value, minor.value) != (12, 8):
        raise RuntimeError("expected CUDA 12.8 nvJitLink")
    # Match the public header's inline wrappers: explicitly call 12.8
    # versioned symbols, not legacy unversioned compatibility exports.
    class LinkAPI:
        def __getattr__(self, name):
            return getattr(dll, "__" + name + "_12_8")
    lib = LinkAPI()
    # CUDA 12.8 nvJitLink headers declare LTOIR enum value 3.
    lib.nvJitLinkCreate.argtypes = [C.POINTER(C.c_void_p), C.c_uint, C.POINTER(C.c_char_p)]
    lib.nvJitLinkAddData.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_size_t, C.c_char_p]
    handle = C.c_void_p()
    flags = (C.c_char_p * 2)(b"-arch=sm_89", b"-lto")
    NVRTC.require(lib.nvJitLinkCreate(C.byref(handle), 2, flags), "nvJitLinkCreate")
    try:
        raw = C.create_string_buffer(data)
        NVRTC.require(lib.nvJitLinkAddData(handle, 3, raw, len(data), b"atomic_witness"), "nvJitLinkAddData")
        rc = lib.nvJitLinkComplete(handle)
        if rc:
            size = C.c_size_t()
            if not lib.nvJitLinkGetErrorLogSize(handle, C.byref(size)):
                log = C.create_string_buffer(size.value)
                if not lib.nvJitLinkGetErrorLog(handle, log):
                    print(log.value.decode(errors="replace"), flush=True)
            NVRTC.require(rc, "nvJitLinkComplete")
        size = C.c_size_t()
        NVRTC.require(lib.nvJitLinkGetLinkedCubinSize(handle, C.byref(size)), "cubin size")
        if not size.value:
            raise RuntimeError("empty linked witness")
        print(f"atomic witness: linked cubin {size.value} bytes", flush=True)
    finally:
        NVRTC.require(lib.nvJitLinkDestroy(C.byref(handle)), "nvJitLinkDestroy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda-root", type=Path, required=True)
    parser.add_argument("--commands", type=Path)
    args = parser.parse_args()
    cuda = args.cuda_root.resolve(strict=True)
    libraries = cuda / "targets/x86_64-linux/lib"
    nvrtc = NVRTC(libraries / "libnvrtc.so.12")
    print("NVRTC version", nvrtc.version, flush=True)
    if nvrtc.version != (12, 8):
        raise RuntimeError("expected CUDA 12.8 NVRTC")
    common = [f"-I{cuda}/include", "-std=c++20", "-rdc=true", "-arch", ARCH]
    nvrtc.compile(WITNESS, "atomic_witness.cu", common + FAST)
    link_witness(libraries / "libnvJitLink.so.12",
                 nvrtc.compile(WITNESS, "atomic_witness.cu", common + LTO, lto=True))
    if args.commands is None:
        return
    commands = json.loads(args.commands.read_text())
    engine_suffix = "/external/madrona/src/mw/cuda_exec.cpp"
    app_suffix = "/src/mgr.cpp"
    common = macro_values(commands, engine_suffix, "MADRONA_NVRTC_OPTIONS")
    sources = macro_values(commands, engine_suffix, "MADRONA_MW_GPU_TASK_GRAPH_INTERNAL_CPP")
    common += ["-arch", ARCH, "-DMADRONA_MWGPU_NUM_SMS=(128_i32)",
               "-DMADRONA_MWGPU_MAX_BLOCKS_PER_SM=(1_i32)"]
    common += macro_values(commands, app_suffix, "GPU_HIDESEEK_COMPILE_FLAGS", allow_empty=True)
    sources += macro_values(commands, app_suffix, "GPU_HIDESEEK_SRC_LIST")
    # Same actual buildKernels dual passes; retain -G for symbol discovery.
    found_init = set()
    user_entries = 0
    for name in sources:
        src = Path(name).read_bytes()
        ptx = nvrtc.compile(src, name, common + FAST).decode(errors="replace")
        found_init.update(p for p in INIT_PREFIXES if p in ptx)
        user_entries += ptx.count(ENTRY_PREFIX)
        nvrtc.compile(src, name, common + LTO +
            ["-DMADRONA_MWGPU_LTO_MODE=1", "-DMADRONA_MWGPU_TASKGRAPH=1"], lto=True)
    if found_init != set(INIT_PREFIXES) or not user_entries:
        raise RuntimeError("missing Madrona PTX entry-point symbols")
    print(f"NVRTC compiled {len(sources)} real TUs in both passes; "
          f"{len(found_init)} init symbols, {user_entries} user entry symbol occurrences; "
          "GPU execution not tested", flush=True)


if __name__ == "__main__":
    main()
