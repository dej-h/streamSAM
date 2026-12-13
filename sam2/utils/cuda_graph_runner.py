"""Lightweight static-shape CUDA graph capture and replay for SAM2 submodules."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


class CapturedGraphEntry:
    """Hold one captured CUDA graph along with its static input/output buffers."""

    def __init__(
        self,
        key: tuple[Any, ...],
        inputs: tuple[torch.Tensor, ...],
        fn: Callable[..., tuple[torch.Tensor, ...]],
        *,
        device: torch.device,
        autocast_enabled: bool,
        autocast_dtype: torch.dtype | None,
        pool: tuple[int, int] | None = None,
        keepalive: tuple[Any, ...] = (),
    ) -> None:
        self.key = key
        self.keepalive = keepalive
        self._inputs = tuple(t.detach().clone() for t in inputs)
        self._last_constant_ids: list[int | None] = [None] * len(inputs)

        capture_stream = torch.cuda.Stream(device=device)
        current_stream = torch.cuda.current_stream(device)
        capture_stream.wait_stream(current_stream)

        autocast_ctx = (
            torch.autocast(
                "cuda",
                dtype=autocast_dtype,
                enabled=autocast_enabled,
                cache_enabled=False,
            )
            if autocast_enabled and autocast_dtype is not None
            else torch.autocast("cuda", enabled=False)
        )

        with torch.cuda.stream(capture_stream), autocast_ctx:
            # Warm up allocations, cuBLAS/cuDNN workspaces and any Inductor kernels.
            for _ in range(2):
                _ = fn(*self._inputs)
        capture_stream.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        graph_kwargs = {"pool": pool} if pool is not None else {}
        with torch.cuda.stream(capture_stream), autocast_ctx:
            with torch.cuda.graph(self._graph, stream=capture_stream, **graph_kwargs):
                self._outputs = fn(*self._inputs)
        current_stream.wait_stream(capture_stream)

    def replay(
        self,
        inputs: tuple[torch.Tensor, ...],
        *,
        constant_mask: tuple[bool, ...] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        for idx, (dst, src) in enumerate(zip(self._inputs, inputs)):
            if constant_mask is not None and constant_mask[idx]:
                src_id = id(src)
                if self._last_constant_ids[idx] == src_id:
                    continue
                dst.copy_(src)
                self._last_constant_ids[idx] = src_id
            else:
                dst.copy_(src)
        self._graph.replay()
        return tuple(out.clone() for out in self._outputs)
