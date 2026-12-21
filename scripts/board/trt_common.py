"""TensorRT helpers for the Jetson (lpcv container): load an engine and run
the whole per-frame path with PyTorch tensors as the engine's I/O buffers.
No pycuda, no trtexec."""
import hashlib
import sys
from pathlib import Path

import tensorrt as trt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import letterbox, decode  # noqa: E402

LOGGER = trt.Logger(trt.Logger.WARNING)

TRT2TORCH = {
    trt.float32: torch.float32,
    trt.float16: torch.float16,
    trt.int32: torch.int32,
    trt.int64: torch.int64,
    trt.int8: torch.int8,
    trt.bool: torch.bool,
}
for _t, _d in (("uint8", torch.uint8), ("bfloat16", torch.bfloat16)):   # present in TensorRT 10
    if hasattr(trt, _t):
        TRT2TORCH[getattr(trt, _t)] = _d


def torch_dtype(trt_dtype, name=""):
    """TensorRT I/O dtype -> torch dtype, with a clear message instead of a bare KeyError."""
    try:
        return TRT2TORCH[trt_dtype]
    except KeyError:
        raise SystemExit(f"engine I/O tensor {name!r} has dtype {trt_dtype}, which trt_common.TRT2TORCH "
                         f"does not map to a torch dtype (known: {sorted(str(k) for k in TRT2TORCH)})")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class EngineRunner:
    """One engine, one execution context, one CUDA stream, fixed buffers.

    `frame(img_gpu)` is the timed per-frame path:
      letterbox on the GPU -> engine -> copy the (300, 6) output to pinned
      host memory -> synchronize -> decode the boxes on the CPU.
    """

    def __init__(self, engine_path):
        self.path = Path(engine_path)
        self.runtime = trt.Runtime(LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(self.path.read_bytes())
        if self.engine is None:
            raise SystemExit(f"could not deserialize {self.path}")
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.buffers, self.inputs, self.outputs = {}, [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = torch_dtype(self.engine.get_tensor_dtype(name), name)
            buf = torch.empty(shape, dtype=dtype, device="cuda")
            self.buffers[name] = buf
            self.ctx.set_tensor_address(name, buf.data_ptr())
            mode = self.engine.get_tensor_mode(name)
            (self.inputs if mode == trt.TensorIOMode.INPUT else self.outputs).append(name)
        if len(self.inputs) != 1 or len(self.outputs) != 1:
            raise SystemExit(f"expected 1 input and 1 output, got {self.inputs} / {self.outputs}")
        self.inp = self.buffers[self.inputs[0]]
        self.out = self.buffers[self.outputs[0]]
        self.host_out = torch.empty(self.out.shape, dtype=self.out.dtype, pin_memory=True)
        _, _, self.H, self.W = self.inp.shape

    def io_summary(self):
        return {n: {"shape": list(b.shape), "dtype": str(b.dtype).replace("torch.", "")}
                for n, b in self.buffers.items()}

    def enqueue(self, img_gpu):
        """Letterbox + engine + async D2H copy, all on self.stream. Returns letterbox meta."""
        with torch.cuda.stream(self.stream):
            _, meta = letterbox(img_gpu, out=self.inp, H=self.H, W=self.W)
            if not self.ctx.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("execute_async_v3 failed")
            self.host_out.copy_(self.out, non_blocking=True)
        return meta

    def frame(self, img_gpu, conf=0.25):
        """The whole per-frame path; returns boxes on the CPU (original pixels)."""
        h0, w0 = img_gpu.shape[:2]
        r, top, left = self.enqueue(img_gpu)
        self.stream.synchronize()
        return decode(self.host_out[0].float(), r, top, left, h0, w0, conf)
