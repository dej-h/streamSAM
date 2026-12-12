from __future__ import annotations

import os
import tempfile
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Lock, Thread
from typing import Literal, Protocol, Sequence, runtime_checkable

import cv2
import numpy as np
from numpy.typing import NDArray
import torch
from PIL import Image

from sam2.utils.misc import load_video_frames
from sam2.utils.rgb_preprocessing import (
    IMAGENET_MEAN, IMAGENET_STD, RGB_PREPROCESSING, preprocess_rgb,
)


VideoInput = str | bytes
FrameLoadingMode = Literal["eager", "lazy"]
RgbMean = tuple[float, float, float]
RgbStd = tuple[float, float, float]


@dataclass(frozen=True)
class FrameSourceMetadata:
    frame_count: int
    video_height: int
    video_width: int
    fps: float | None
    image_size: int
    preprocessing_identity: str


@dataclass(frozen=True)
class FrameSourceStats:
    capacity: int
    current_depth: int
    maximum_depth: int
    decoded_frames: int
    seek_count: int
    wait_count: int
    wait_seconds: float
    closed: bool


class LiveResolutionChanged(ValueError):
    """A frame no longer matches the dimensions of the current tracking epoch."""


class FrameStorage(Protocol):
    """Indexed tensor access shared by eager tensors, loaders and frame sources."""
    def __len__(self) -> int: ...

    def __getitem__(self, index: int, /) -> torch.Tensor: ...


@runtime_checkable
class FrameSource(FrameStorage, Protocol):
    @property
    def metadata(self) -> FrameSourceMetadata: ...

    def stats(self) -> FrameSourceStats: ...

    def close(self) -> None: ...


class EagerFrameSource:
    def __init__(
        self,
        frames: FrameStorage,
        metadata: FrameSourceMetadata,
    ) -> None:
        if len(frames) != metadata.frame_count:
            raise ValueError("frame count does not match eager frame storage")
        self._frames = frames
        self._metadata = metadata
        self._closed = False

    @property
    def metadata(self) -> FrameSourceMetadata:
        return self._metadata

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, index: int) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("frame source is closed")
        return self._frames[index]

    def stats(self) -> FrameSourceStats:
        frame_count = len(self._frames)
        return FrameSourceStats(
            capacity=frame_count,
            current_depth=frame_count if not self._closed else 0,
            maximum_depth=frame_count,
            decoded_frames=frame_count,
            seek_count=0,
            wait_count=0,
            wait_seconds=0.0,
            closed=self._closed,
        )

    def close(self) -> None:
        self._closed = True


class RgbFrameSource(ABC):
    """Expose native RGB for staging and normalized tensors for indexed access."""

    def __init__(
        self, image_size: int, img_mean: RgbMean = IMAGENET_MEAN, img_std: RgbStd = IMAGENET_STD,
    ) -> None:
        self._image_size = image_size
        self.mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]
        self._device_stats: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
        self.preprocessing_identity = _preprocessing_identity(image_size, img_mean, img_std)

    def _stats_on_device(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        stats = self._device_stats.get(device)
        if stats is None:
            stats = (self.mean.to(device), self.std.to(device))
            self._device_stats[device] = stats
        return stats

    @abstractmethod
    def read_rgb(self, index: int) -> torch.Tensor:
        """Return a native HWC uint8 frame on the CPU."""

    def frame_on_device(self, index: int, device: torch.device) -> torch.Tensor:
        mean, std = self._stats_on_device(device)
        return preprocess_rgb(self.read_rgb(index), self._image_size, mean, std)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.frame_on_device(index, torch.device("cpu"))


class LiveVideoFrameSource(RgbFrameSource):
    """Expose the current live frame through the existing indexed frame contract.

    Indices count frames accepted for inference and advance by one on each append.
    Only the current frame is readable. The predictor retains temporal features
    separately, so earlier image tensors need not stay in this source.
    """

    def __init__(
        self,
        first_bgr_frame: NDArray[np.uint8],
        image_size: int,
        img_mean: RgbMean = IMAGENET_MEAN,
        img_std: RgbStd = IMAGENET_STD,
        *,
        color_order: Literal["bgr", "rgb"] = "bgr",
    ) -> None:
        if image_size <= 0:
            raise ValueError("image size must be positive")
        height, width = _frame_dimensions(first_bgr_frame, color_order)
        super().__init__(image_size, img_mean, img_std)
        self._video_height = height
        self._video_width = width
        self._lock = Lock()
        self._current_frame = (
            _rgb_tensor_from_rgb(first_bgr_frame)
            if color_order == "rgb"
            else _rgb_tensor(first_bgr_frame)
        )
        self._current_index = 0
        self._closed = False
        self._cuda_device: torch.device | None = None
        self._pinned_slots: tuple[tuple[torch.Tensor, NDArray[np.uint8], torch.cuda.Event], ...] = ()
        self._pinned_recorded: list[bool] = []
        self._next_pinned_slot = 0
        self._device_rgb: torch.Tensor | None = None
        self._device_frame: torch.Tensor | None = None

    def _ensure_cuda_buffers(self, device: torch.device) -> None:
        if self._cuda_device == device and self._device_frame is not None:
            return
        shape = (self._video_height, self._video_width, 3)
        slots = []
        with torch.cuda.device(device):
            for _ in range(2):
                host = torch.empty(shape, dtype=torch.uint8, device="cpu", pin_memory=True)
                slots.append((host, host.numpy(), torch.cuda.Event(enable_timing=False)))
            self._device_rgb = torch.empty(shape, dtype=torch.uint8, device=device)
            self._device_frame = torch.empty(
                (3, self._image_size, self._image_size), dtype=torch.float32, device=device
            )
        self._pinned_slots = tuple(slots)
        self._pinned_recorded = [False, False]
        self._next_pinned_slot = 0
        self._cuda_device = device

    def frame_on_device(self, index: int, device: torch.device) -> torch.Tensor:
        if device.type != "cuda":
            return super().frame_on_device(index, device)
        source = self.read_rgb(index)
        self._ensure_cuda_buffers(device)
        assert self._device_rgb is not None and self._device_frame is not None
        slot_idx = self._next_pinned_slot
        self._next_pinned_slot = (slot_idx + 1) & 1
        host_tensor, host_np, copy_done = self._pinned_slots[slot_idx]
        if self._pinned_recorded[slot_idx] and not copy_done.query():
            copy_done.synchronize()
        np.copyto(host_np, source.numpy())
        self._device_rgb.copy_(host_tensor, non_blocking=True)
        copy_done.record(torch.cuda.current_stream(device))
        self._pinned_recorded[slot_idx] = True
        mean, std = self._stats_on_device(device)
        return preprocess_rgb(
            self._device_rgb, self._image_size, mean, std, out=self._device_frame
        )

    @property
    def metadata(self) -> FrameSourceMetadata:
        with self._lock:
            return FrameSourceMetadata(
                frame_count=self._current_index + 1,
                video_height=self._video_height,
                video_width=self._video_width,
                fps=None,
                image_size=self._image_size,
                preprocessing_identity=self.preprocessing_identity,
            )

    def __len__(self) -> int:
        with self._lock:
            return self._current_index + 1

    def read_rgb(self, index: int) -> torch.Tensor:
        with self._lock:
            if self._closed:
                raise RuntimeError("live frame source is closed")
            if index != self._current_index:
                raise IndexError(f"live frame {index} is no longer available")
            return self._current_frame

    def append_bgr_frame(self, bgr_frame: NDArray[np.uint8]) -> int:
        height, width = _bgr_dimensions(bgr_frame)
        if (height, width) != (self._video_height, self._video_width):
            raise LiveResolutionChanged(
                "live video dimensions changed; start a new tracking session"
            )
        rgb = _rgb_tensor(bgr_frame)
        with self._lock:
            if self._closed:
                raise RuntimeError("live frame source is closed")
            self._current_index += 1
            self._current_frame = rgb
            return self._current_index

    def append_rgb_frame(self, rgb_frame: NDArray[np.uint8]) -> int:
        height, width = _frame_dimensions(rgb_frame, "rgb")
        if (height, width) != (self._video_height, self._video_width):
            raise LiveResolutionChanged(
                "live video dimensions changed; start a new tracking session"
            )
        rgb = _rgb_tensor_from_rgb(rgb_frame)
        with self._lock:
            if self._closed:
                raise RuntimeError("live frame source is closed")
            self._current_index += 1
            self._current_frame = rgb
            return self._current_index

    def stats(self) -> FrameSourceStats:
        with self._lock:
            return FrameSourceStats(
                capacity=1,
                current_depth=0 if self._closed else 1,
                maximum_depth=1,
                decoded_frames=self._current_index + 1,
                seek_count=0,
                wait_count=0,
                wait_seconds=0.0,
                closed=self._closed,
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._current_frame = torch.empty(0)
            self._pinned_slots = ()
            self._pinned_recorded = []
            self._device_rgb = None
            self._device_frame = None
            self._cuda_device = None
            self._device_stats.clear()


class SequentialMp4FrameSource(RgbFrameSource):
    """Pull native RGB frames into a bounded CPU queue.

    Sequential annotation can retain the original BGR frames. Their window
    covers the RGB queue, the current prediction, and one adjacent frame
    prefetched by the GPU stager.
    """

    def __init__(
        self,
        video_path: VideoInput,
        image_size: int,
        capacity: int,
        img_mean: RgbMean,
        img_std: RgbStd,
        pin_memory: bool = False,
        retain_original_frames: bool = False,
    ) -> None:
        if image_size <= 0:
            raise ValueError("image size must be positive")
        if capacity <= 0:
            raise ValueError("frame source capacity must be positive")

        self._video_path, self._temporary_video_path = self._materialize_video_path(
            video_path
        )
        metadata_capture = self._open_capture()
        try:
            frame_count = int(metadata_capture.get(cv2.CAP_PROP_FRAME_COUNT))
            video_height = int(metadata_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            video_width = int(metadata_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            fps_value = float(metadata_capture.get(cv2.CAP_PROP_FPS))
        finally:
            metadata_capture.release()
        if frame_count <= 0:
            self._cleanup_temporary_video()
            raise RuntimeError("video contains no frames")
        if video_height <= 0 or video_width <= 0:
            self._cleanup_temporary_video()
            raise RuntimeError("video dimensions are unavailable")

        super().__init__(image_size, img_mean, img_std)
        self._metadata = FrameSourceMetadata(
            frame_count=frame_count,
            video_height=video_height,
            video_width=video_width,
            fps=fps_value if fps_value > 0 else None,
            image_size=image_size,
            preprocessing_identity=self.preprocessing_identity,
        )
        self._capacity = capacity
        self._pin_memory = pin_memory and torch.cuda.is_available()
        self._condition = Condition()
        self._frames: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._original_frames: OrderedDict[int, NDArray[np.uint8]] | None = (
            OrderedDict() if retain_original_frames else None
        )
        self._generation = 0
        self._decode_index = 0
        self._seek_request: tuple[int, int] | None = None
        self._closed = False
        self._exception: BaseException | None = None
        self._decoded_frames = 0
        self._seek_count = 0
        self._wait_count = 0
        self._wait_seconds = 0.0
        self._maximum_depth = 0
        self._thread = Thread(
            target=self._decode_loop,
            name="sam2-sequential-frame-source",
            daemon=True,
        )
        self._thread.start()

    @property
    def metadata(self) -> FrameSourceMetadata:
        return self._metadata

    def __len__(self) -> int:
        return self._metadata.frame_count

    def __getitem__(self, index: int) -> torch.Tensor:
        frame = super().__getitem__(index)
        return frame.pin_memory() if self._pin_memory else frame

    def read_rgb(self, index: int) -> torch.Tensor:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        with self._condition:
            while True:
                self._raise_if_unavailable_locked()
                frame = self._frames.pop(index, None)
                if frame is not None:
                    self._drop_frames_before_locked(index)
                    self._condition.notify_all()
                    return frame

                # Skipping the entire queue can free a sleeping decoder's
                # last slot without a seek. Wake it before waiting for input.
                self._drop_frames_before_locked(index)
                self._condition.notify_all()
                if self._requires_seek_locked(index):
                    self._request_seek_locked(index)

                wait_started_at = time.perf_counter()
                self._wait_count += 1
                self._condition.wait()
                self._wait_seconds += time.perf_counter() - wait_started_at

    def rewind_original_frames(self) -> bool:
        """Return whether starting another annotation pass requires a seek."""
        with self._condition:
            self._raise_if_unavailable_locked()
            if self._original_frames is None:
                raise RuntimeError("this frame source does not retain original frames")
            if 0 not in self._original_frames and self._decode_index > 0:
                self._request_seek_locked(0)
                return True
            return False

    def original_frame(self, index: int, *, consume: bool = True) -> NDArray[np.uint8]:
        """Read an original frame for an ordered annotation pass.

        A consuming read follows inference at the same index and releases any
        queued tensor for a cached prediction. The first-frame preview can read
        without consuming it.
        """
        if index < 0 or index >= len(self):
            raise IndexError(index)
        with self._condition:
            originals = self._original_frames
            if originals is None:
                raise RuntimeError("this frame source does not retain original frames")
            while True:
                self._raise_if_unavailable_locked()
                original = originals.get(index)
                if original is not None:
                    if consume:
                        del originals[index]
                        self._drop_frames_before_locked(index + 1)
                        self._condition.notify_all()
                    return original
                if index < self._decode_index and self._seek_request is None:
                    raise RuntimeError(f"original frame {index} is no longer available")
                self._condition.wait()

    def stats(self) -> FrameSourceStats:
        with self._condition:
            return FrameSourceStats(
                capacity=self._capacity,
                current_depth=len(self._frames),
                maximum_depth=self._maximum_depth,
                decoded_frames=self._decoded_frames,
                seek_count=self._seek_count,
                wait_count=self._wait_count,
                wait_seconds=self._wait_seconds,
                closed=self._closed,
            )

    def close(self) -> None:
        with self._condition:
            should_join = not self._closed
            if should_join:
                self._closed = True
                self._frames.clear()
                if self._original_frames is not None:
                    self._original_frames.clear()
                self._condition.notify_all()
        if should_join:
            self._thread.join()
        self._cleanup_temporary_video()

    def _decode_loop(self) -> None:
        decode_index = 0
        generation = 0
        capture: cv2.VideoCapture | None = None
        try:
            capture = self._open_capture()
            while True:
                seek_index: int | None = None
                with self._condition:
                    while True:
                        if self._closed:
                            return
                        if self._seek_request is not None:
                            seek_index, generation = self._seek_request
                            self._seek_request = None
                            decode_index = seek_index
                            self._decode_index = decode_index
                            break
                        if (
                            decode_index < len(self)
                            and len(self._frames) < self._capacity
                        ):
                            self._decode_index = decode_index
                            break
                        self._condition.wait()

                if seek_index is not None:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, seek_index)
                decoded, bgr_frame = capture.read()
                if not decoded:
                    raise RuntimeError(f"failed to decode frame {decode_index}")
                frame = _rgb_tensor(bgr_frame)

                with self._condition:
                    if self._closed:
                        return
                    if generation != self._generation:
                        continue
                    self._frames[decode_index] = frame
                    if self._original_frames is not None:
                        self._original_frames[decode_index] = bgr_frame
                        if len(self._original_frames) > self._capacity + 2:
                            self._original_frames.popitem(last=False)
                    self._decoded_frames += 1
                    self._maximum_depth = max(
                        self._maximum_depth, len(self._frames)
                    )
                    decode_index += 1
                    self._decode_index = decode_index
                    self._condition.notify_all()
        except BaseException as error:
            with self._condition:
                self._exception = error
                self._condition.notify_all()
        finally:
            if capture is not None:
                capture.release()

    def _open_capture(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(self._video_path)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"failed to open MP4 video {self._video_path}")
        return capture

    @staticmethod
    def _materialize_video_path(video_path: VideoInput) -> tuple[str, Path | None]:
        if isinstance(video_path, str):
            return video_path, None
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temporary:
            temporary.write(video_path)
            return temporary.name, Path(temporary.name)

    def _cleanup_temporary_video(self) -> None:
        if self._temporary_video_path is None:
            return
        self._temporary_video_path.unlink(missing_ok=True)
        self._temporary_video_path = None

    def _drop_frames_before_locked(self, index: int) -> None:
        for frame_index in tuple(self._frames):
            if frame_index < index:
                del self._frames[frame_index]

    def _requires_seek_locked(self, index: int) -> bool:
        if self._seek_request is not None:
            return self._seek_request[0] != index
        if index < self._decode_index:
            return True
        return index >= self._decode_index + self._capacity

    def _request_seek_locked(self, index: int) -> None:
        self._generation += 1
        self._frames.clear()
        if self._original_frames is not None:
            self._original_frames.clear()
        self._seek_request = (index, self._generation)
        self._seek_count += 1
        self._condition.notify_all()

    def _raise_if_unavailable_locked(self) -> None:
        if self._exception is not None:
            raise RuntimeError("frame decode worker failed") from self._exception
        if self._closed:
            raise RuntimeError("frame source is closed")


class SequentialImageFrameSource(RgbFrameSource):
    """Prefetch images from a borrowed, stable path sequence into a bounded queue.

    The sequence must support concurrent reads and outlive this source. Its
    contents are never copied. One consumer may request arbitrary frame indices;
    a future decode failure cannot invalidate an earlier buffered frame.
    """

    def __init__(
        self,
        frame_paths: Sequence[Path],
        image_size: int,
        capacity: int,
        img_mean: RgbMean = IMAGENET_MEAN,
        img_std: RgbStd = IMAGENET_STD,
    ) -> None:
        if image_size <= 0:
            raise ValueError("image size must be positive")
        if capacity <= 0:
            raise ValueError("frame source capacity must be positive")

        if not frame_paths:
            raise ValueError("image source needs at least one frame")

        super().__init__(image_size, img_mean, img_std)
        with Image.open(frame_paths[0]) as first:
            video_width, video_height = first.size
        self._metadata = FrameSourceMetadata(
            frame_count=len(frame_paths),
            video_height=video_height,
            video_width=video_width,
            fps=None,
            image_size=image_size,
            preprocessing_identity=self.preprocessing_identity,
        )
        self._frame_paths = frame_paths
        self._capacity = capacity
        self._condition = Condition()
        self._frames: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._next_decode_index = 0
        self._inflight_index: int | None = None
        self._generation = 0
        self._worker_error: tuple[int, BaseException] | None = None
        self._closed = False
        self._decoded_frames = 0
        self._seek_count = 0
        self._wait_count = 0
        self._wait_seconds = 0.0
        self._maximum_depth = 0
        self._worker = Thread(
            target=self._decode_loop,
            name="sam2-image-decoder",
            daemon=True,
        )
        self._worker.start()

    @property
    def metadata(self) -> FrameSourceMetadata:
        return self._metadata

    def __len__(self) -> int:
        return len(self._frame_paths)

    def read_rgb(self, index: int) -> torch.Tensor:
        if index < 0 or index >= len(self):
            raise IndexError(f"frame index {index} is outside the image sequence")

        wait_started_at = time.perf_counter()
        waited = False
        with self._condition:
            if self._closed:
                raise RuntimeError("frame source is closed")
            while index not in self._frames:
                self._raise_frame_error_locked(index)
                if self._closed:
                    raise RuntimeError("frame source closed before frame was decoded")
                if index != self._inflight_index:
                    # Clear unwanted queued frames even if this is the next
                    # decode index: a full queue would otherwise block both
                    # producer and consumer. Supersede an unrelated in-flight
                    # decode so its later failure cannot stall this request.
                    self._generation += 1
                    self._frames.clear()
                    self._worker_error = None
                    self._next_decode_index = index
                    self._seek_count += 1
                    self._condition.notify_all()
                waited = True
                self._condition.wait()

            frame = self._frames.pop(index)
            if waited:
                self._wait_count += 1
                self._wait_seconds += time.perf_counter() - wait_started_at
            self._condition.notify_all()
            return frame

    def stats(self) -> FrameSourceStats:
        with self._condition:
            return FrameSourceStats(
                capacity=self._capacity,
                current_depth=len(self._frames),
                maximum_depth=self._maximum_depth,
                decoded_frames=self._decoded_frames,
                seek_count=self._seek_count,
                wait_count=self._wait_count,
                wait_seconds=self._wait_seconds,
                closed=self._closed,
            )

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._frames.clear()
            self._condition.notify_all()
        self._worker.join()

    def _decode_loop(self) -> None:
        while True:
            with self._condition:
                while (
                    not self._closed
                    and (
                        len(self._frames) >= self._capacity
                        or self._next_decode_index >= len(self)
                        or self._worker_error is not None
                    )
                ):
                    self._condition.wait()
                if self._closed:
                    return
                frame_idx = self._next_decode_index
                self._inflight_index = frame_idx
                generation = self._generation
                self._next_decode_index += 1

            try:
                frame = self._decode_frame(frame_idx)
            except BaseException as error:
                with self._condition:
                    if generation == self._generation:
                        self._worker_error = (frame_idx, error)
                    self._inflight_index = None
                    self._condition.notify_all()
                continue

            with self._condition:
                if self._closed:
                    return
                if generation != self._generation:
                    if self._inflight_index == frame_idx:
                        self._inflight_index = None
                    self._condition.notify_all()
                    continue
                self._frames[frame_idx] = frame
                self._inflight_index = None
                self._decoded_frames += 1
                self._maximum_depth = max(
                    self._maximum_depth, len(self._frames)
                )
                self._condition.notify_all()

    def _decode_frame(self, frame_idx: int) -> torch.Tensor:
        with Image.open(self._frame_paths[frame_idx]) as image:
            width, height = image.size
            frame = torch.from_numpy(np.array(image.convert("RGB")))
        if (height, width) != (self._metadata.video_height, self._metadata.video_width):
            raise ValueError(
                f"frame {frame_idx} has dimensions {width}x{height}; expected "
                f"{self._metadata.video_width}x{self._metadata.video_height}"
            )
        return frame

    def _raise_frame_error_locked(self, index: int) -> None:
        if self._worker_error is not None and self._worker_error[0] == index:
            raise RuntimeError(f"image decoder failed at frame {index}") from self._worker_error[1]


class SequentialImageDirectoryFrameSource(SequentialImageFrameSource):
    """Compatibility input for numbered JPEG directories; paths are materialized."""

    _IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".JPG", ".JPEG"})

    def __init__(self, video_path: str, image_size: int, capacity: int,
                 img_mean: RgbMean, img_std: RgbStd) -> None:
        directory = Path(video_path).expanduser().resolve()
        if not directory.is_dir():
            raise NotADirectoryError(directory)
        paths = sorted((p for p in directory.iterdir() if p.suffix in self._IMAGE_SUFFIXES),
                       key=lambda p: int(p.stem))
        if not paths:
            raise RuntimeError(f"no numbered JPEG images found in {directory}")
        super().__init__(paths, image_size, capacity, img_mean, img_std)


def validate_frame_source(source: FrameSource, image_size: int) -> None:
    """Check the normalized input contract before allocating predictor state."""
    metadata = source.metadata
    if len(source) <= 0 or metadata.frame_count != len(source):
        raise ValueError("frame source must have a positive, matching frame count")
    if min(metadata.video_height, metadata.video_width) <= 0:
        raise ValueError("frame source dimensions must be positive")
    expected = _preprocessing_identity(image_size, IMAGENET_MEAN, IMAGENET_STD)
    if metadata.image_size != image_size or metadata.preprocessing_identity != expected:
        raise ValueError("frame source preprocessing does not match the predictor")
    if source.stats().closed:
        raise ValueError("frame source is already closed")


def create_video_frame_source(
    *,
    video_path: VideoInput,
    image_size: int,
    offload_video_to_cpu: bool,
    loading_mode: FrameLoadingMode,
    buffer_capacity: int,
    img_mean: RgbMean = IMAGENET_MEAN,
    img_std: RgbStd = IMAGENET_STD,
    async_loading_frames: bool = False,
    compute_device: torch.device = torch.device("cuda"),
    retain_original_frames: bool = False,
) -> FrameSource:
    is_mp4_input = isinstance(video_path, bytes) or os.path.splitext(video_path)[
        -1
    ] in (".mp4", ".MP4")
    if retain_original_frames and (loading_mode != "lazy" or not is_mp4_input):
        raise ValueError("retaining original frames requires lazy MP4 input")
    if loading_mode == "lazy":
        if is_mp4_input:
            return SequentialMp4FrameSource(
                video_path=video_path,
                image_size=image_size,
                capacity=buffer_capacity,
                img_mean=img_mean,
                img_std=img_std,
                # Pinning every decoded tensor makes PyTorch's pinned allocator retain
                # host memory over long videos. A bounded GPU stager must own and reuse
                # pinned buffers instead of making them part of the decoder queue.
                pin_memory=False,
                retain_original_frames=retain_original_frames,
            )
        if isinstance(video_path, str) and os.path.isdir(video_path):
            return SequentialImageDirectoryFrameSource(
                video_path=video_path,
                image_size=image_size,
                capacity=buffer_capacity,
                img_mean=img_mean,
                img_std=img_std,
            )
        raise ValueError(
            "lazy frame loading supports MP4 input or a numbered JPEG directory"
        )

    if is_mp4_input:
        source = SequentialMp4FrameSource(
            video_path=video_path,
            image_size=image_size,
            capacity=buffer_capacity,
            img_mean=img_mean,
            img_std=img_std,
            pin_memory=False,
        )
        metadata = source.metadata
        frames = torch.empty(
            (len(source), 3, image_size, image_size),
            dtype=torch.float32,
            device="cpu" if offload_video_to_cpu else compute_device,
        )
        try:
            for frame_idx in range(len(source)):
                frames[frame_idx].copy_(source.frame_on_device(frame_idx, frames.device))
        finally:
            source.close()
        return EagerFrameSource(frames=frames, metadata=metadata)

    frames, video_height, video_width = load_video_frames(
        video_path=video_path,
        image_size=image_size,
        offload_video_to_cpu=offload_video_to_cpu,
        img_mean=img_mean,
        img_std=img_std,
        async_loading_frames=async_loading_frames,
        compute_device=compute_device,
    )
    if video_height is None or video_width is None:
        raise ValueError("decoded image dimensions are unavailable")
    return EagerFrameSource(
        frames=frames,
        metadata=FrameSourceMetadata(
            frame_count=len(frames),
            video_height=video_height,
            video_width=video_width,
            fps=None,
            image_size=image_size,
            preprocessing_identity=_preprocessing_identity(
                image_size, img_mean, img_std
            ),
        ),
    )


def _preprocessing_identity(
    image_size: int, img_mean: RgbMean, img_std: RgbStd
) -> str:
    return f"{RGB_PREPROCESSING}-{image_size}:mean={img_mean}:std={img_std}"


def _frame_dimensions(frame: np.ndarray, color_order: Literal["bgr", "rgb"]) -> tuple[int, int]:
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError(f"a live frame must be a uint8 {color_order.upper()} image with three channels")
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("a live frame must have positive dimensions")
    return height, width


def _bgr_dimensions(bgr_frame: np.ndarray) -> tuple[int, int]:
    return _frame_dimensions(bgr_frame, "bgr")


def _rgb_tensor(bgr_frame: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))


def _rgb_tensor_from_rgb(rgb_frame: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb_frame))
