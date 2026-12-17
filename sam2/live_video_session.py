"""Forward-only SAM 2 tracking on frames supplied by a live source."""

from __future__ import annotations

import time
from collections.abc import Generator
from dataclasses import dataclass
from types import TracebackType
from typing import Generic, Literal, TypedDict, TypeVar, cast, overload

import numpy as np
from numpy.typing import NDArray
import torch

from sam2.live_frame import CapturedFrame, CapturedRgbFrame, LiveFrame
from sam2.sam2_video_predictor import (
    CommittedVideoFrame,
    FrameOutput,
    SAM2VideoPredictor,
    VideoFramePrediction,
)
from sam2.utils.video_stream import LiveVideoFrameSource


class _StoredOutputs(TypedDict):
    cond_frame_outputs: dict[int, FrameOutput]
    non_cond_frame_outputs: dict[int, FrameOutput]


class _LiveInferenceState(TypedDict):
    num_frames: int
    output_dict: _StoredOutputs
    cached_features: dict[int, object]
    constants: dict[str, object]


_MaskArray = TypeVar("_MaskArray", NDArray[np.bool_], torch.Tensor)


@dataclass
class _PendingFrame:
    iterator: Generator[VideoFramePrediction, None, None]
    prediction: VideoFramePrediction


def _prompt_arrays(
    points: NDArray[np.float32], labels: NDArray[np.int32] | None, *, allow_empty: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    coords = np.asarray(points, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[1] != 2 or (not allow_empty and not len(coords)):
        raise ValueError("points must have shape (N, 2) and contain a point when prompting")
    if not np.isfinite(coords).all():
        raise ValueError("points must contain finite coordinates")
    if labels is None:
        return coords, np.ones(len(coords), dtype=np.int32)
    values = np.asarray(labels)
    if values.shape != (len(coords),) or not np.isin(values, (0, 1)).all():
        raise ValueError("labels must have shape (N,) with values 0 or 1")
    return coords, values.astype(np.int32, copy=False)


@dataclass(frozen=True)
class LiveMaskResult(Generic[_MaskArray]):
    processed_index: int
    decoded_sequence: int
    presentation_time_seconds: float | None
    receive_to_mask_seconds: float
    object_ids: tuple[int, ...]
    masks: _MaskArray


@dataclass(frozen=True)
class LiveFrameReceipt:
    """Source identity and timing for a frame accepted by the live session."""

    decoded_sequence: int
    received_at_monotonic: float
    presentation_time_seconds: float | None


@dataclass(frozen=True, kw_only=True)
class LiveFramePrediction(VideoFramePrediction):
    """A live candidate with both its model index and its source identity."""

    source: LiveFrameReceipt


@dataclass(frozen=True, kw_only=True)
class LiveCommittedFrame(CommittedVideoFrame):
    """Committed live logits and the source identity of their candidate."""

    source: LiveFrameReceipt


class LiveVideoSession(Generic[_MaskArray]):
    """Feed arriving frames through the existing SAM 2 predict/commit core.

    A session tracks one prompted object forward. The caller selects which decoded
    frames to submit. The session assigns consecutive indices to accepted frames
    for temporal memory and returns the original decoded sequence with each mask.
    Set ``mask_output="tensor"`` to keep boolean masks on the inference device.
    The default returns writable NumPy-owned arrays on CPU.
    Start a new session after a source discontinuity or resolution change.
    """

    @overload
    def __init__(
        self: LiveVideoSession[NDArray[np.bool_]],
        predictor: SAM2VideoPredictor,
        first_frame: LiveFrame,
        *,
        mask_output: Literal["numpy"] = "numpy",
        offload_state_to_cpu: bool = True,
        enable_gpu_frame_staging: bool = True,
        _preserve_first_frame_features: bool = False,
    ) -> None: ...

    @overload
    def __init__(
        self: LiveVideoSession[torch.Tensor],
        predictor: SAM2VideoPredictor,
        first_frame: LiveFrame,
        *,
        mask_output: Literal["tensor"],
        offload_state_to_cpu: bool = True,
        enable_gpu_frame_staging: bool = True,
        _preserve_first_frame_features: bool = False,
    ) -> None: ...

    def __init__(
        self,
        predictor: SAM2VideoPredictor,
        first_frame: LiveFrame,
        *,
        mask_output: Literal["numpy", "tensor"] = "numpy",
        offload_state_to_cpu: bool = True,
        enable_gpu_frame_staging: bool = True,
        _preserve_first_frame_features: bool = False,
    ) -> None:
        if mask_output not in ("numpy", "tensor"):
            raise ValueError("mask_output must be 'numpy' or 'tensor'")
        self._predictor = predictor
        self._mask_output = mask_output
        if isinstance(first_frame, CapturedRgbFrame):
            self._frame_source = LiveVideoFrameSource(
                first_frame.rgb, image_size=predictor.image_size, color_order="rgb"
            )
        else:
            self._frame_source = LiveVideoFrameSource(
                first_frame.bgr, image_size=predictor.image_size
            )
        # The predictor stores inference state in a heterogeneous dictionary.
        # The live session types describe the fields it reads and updates.
        # Model inference stays in the predictor.
        state = None
        try:
            state = predictor.init_live_state(
                self._frame_source,
                offload_state_to_cpu=offload_state_to_cpu,
                enable_gpu_frame_staging=enable_gpu_frame_staging,
                preserve_first_frame_features=_preserve_first_frame_features,
            )
            predictor.enable_forward_history(state, max_objects=1)
        except BaseException:
            if state is not None:
                predictor.close_video_source(state)
            else:
                self._frame_source.close()
            raise
        self._state = cast(_LiveInferenceState, state)
        self._current_frame: LiveFrame | None = first_frame
        self._prompted = False
        self._next_frame = 0
        self._pending: _PendingFrame | None = None

    def prompt_point(
        self, x: float, y: float, *, obj_id: int = 1
    ) -> LiveMaskResult[_MaskArray]:
        """Prompt the first frame in its original pixel coordinates."""
        return self.prompt_points(np.array([[x, y]], dtype=np.float32), obj_id=obj_id)

    def prompt_points(
        self,
        points: NDArray[np.float32],
        *,
        labels: NDArray[np.int32] | None = None,
        obj_id: int = 1,
        mask: NDArray[np.bool_] | None = None,
    ) -> LiveMaskResult[_MaskArray]:
        """Prompt and commit the first frame using labeled pixel coordinates."""
        self.seed_points(points, labels=labels, obj_id=obj_id, mask=mask)
        return self._commit_current()

    def seed_points(
        self,
        points: NDArray[np.float32],
        *,
        labels: NDArray[np.int32] | None = None,
        obj_id: int = 1,
        mask: NDArray[np.bool_] | None = None,
    ) -> None:
        """Stage first-frame points for the next call to predict.

        Include labels are 1 and exclude labels are 0. Omitted labels include
        every point. A full-resolution boolean mask provides a spatial
        estimate for point refinement. Dense positive point sets need this
        shape context to avoid overwhelming the sparse prompt decoder. The
        mask is a decoder hint; it does not restore another session's memory.
        """
        frame = self._require_unprompted()
        coords, labels = _prompt_arrays(points, labels)
        frame_hw = frame.rgb.shape[:2] if isinstance(frame, CapturedRgbFrame) else frame.bgr.shape[:2]
        if mask is not None and (
            mask.dtype != np.bool_ or mask.shape != frame_hw
        ):
            raise ValueError("mask must be boolean and match the first frame dimensions")
        try:
            if mask is not None:
                self._predictor.add_new_mask(
                    inference_state=self._state, frame_idx=0, obj_id=obj_id, mask=mask
                )
            self._predictor.add_new_points_or_box(
                inference_state=self._state, frame_idx=0, obj_id=obj_id,
                points=coords, labels=labels,
            )
        except BaseException:
            self.close()
            raise
        self._prompted = True

    def prompt_box(
        self, box: tuple[float, float, float, float], *, obj_id: int = 1
    ) -> LiveMaskResult[_MaskArray]:
        """Prompt the first frame with an (x0, y0, x1, y1) box."""
        self._require_unprompted()
        try:
            self._predictor.add_new_points_or_box(
                inference_state=self._state, frame_idx=0, obj_id=obj_id,
                box=np.asarray(box, dtype=np.float32),
            )
        except BaseException:
            self.close()
            raise
        self._prompted = True
        return self._commit_current()

    def submit_frame(self, frame: LiveFrame) -> None:
        """Supply the next frame to a caller that advances through predict()."""
        previous = self._require_open()
        if self._next_frame < self._state["num_frames"]:
            raise RuntimeError("commit the current live frame before submitting another")
        if frame.decoded_sequence <= previous.decoded_sequence:
            raise ValueError("decoded frame sequence must increase")
        if isinstance(frame, CapturedRgbFrame):
            frame_idx = self._frame_source.append_rgb_frame(frame.rgb)
        else:
            frame_idx = self._frame_source.append_bgr_frame(frame.bgr)
        self._state["num_frames"] = frame_idx + 1
        self._current_frame = frame

    def predict(self, frame: LiveFrame | None = None) -> LiveFramePrediction:
        """Return one candidate, including native logits for a tracked frame.

        Call without a frame for the seeded first frame or a submitted frame.
        The caller must commit it before accepting another frame.
        """
        if frame is not None:
            self.submit_frame(frame)
        current_frame = self._require_open()
        pending = self._predict_current(expose_geometry=True)
        prediction = pending.prediction
        candidate = LiveFramePrediction(
            frame_idx=prediction.frame_idx,
            object_ids=prediction.object_ids,
            mask_logits=prediction.mask_logits,
            _commit_token=prediction._commit_token,
            memory_mask_logits=prediction.memory_mask_logits,
            object_score_logits=prediction.object_score_logits,
            source=LiveFrameReceipt(
                decoded_sequence=current_frame.decoded_sequence,
                received_at_monotonic=current_frame.received_at_monotonic,
                presentation_time_seconds=current_frame.presentation_time_seconds,
            ),
        )
        pending.prediction = candidate
        return candidate

    def commit(
        self,
        prediction: LiveFramePrediction | None = None,
        *,
        geometry_mask_delta: torch.Tensor | None = None,
    ) -> LiveCommittedFrame:
        """Commit the pending candidate with an optional native memory delta."""
        self._require_open()
        pending = self._pending
        if pending is None or not isinstance(pending.prediction, LiveFramePrediction):
            raise RuntimeError("no live frame is awaiting commit")
        if prediction is not None and prediction is not pending.prediction:
            raise ValueError("prediction does not match the pending live frame")
        source = pending.prediction.source
        committed = self._commit_pending(pending, geometry_mask_delta=geometry_mask_delta)
        return LiveCommittedFrame(
            frame_idx=committed.frame_idx,
            object_ids=committed.object_ids,
            mask_logits=committed.mask_logits,
            source=source,
        )

    def track(self, frame: LiveFrame) -> LiveMaskResult[_MaskArray]:
        """Track and commit the next received frame."""
        self.submit_frame(frame)
        return self._commit_current()

    @property
    def retained_output_count(self) -> int:
        outputs = self._state["output_dict"]
        return len(outputs["cond_frame_outputs"]) + len(
            outputs["non_cond_frame_outputs"]
        )

    def close(self) -> None:
        if self._current_frame is None:
            return
        self._current_frame = None
        pending, self._pending = self._pending, None
        try:
            if pending is not None:
                pending.iterator.close()
        finally:
            try:
                self._predictor.close_video_source(self._state)
            finally:
                self._predictor.reset_state(self._state)
                self._state["cached_features"].clear()
                self._state.pop("_prepared_features_cache", None)
                self._state["constants"].clear()

    def __enter__(self) -> LiveVideoSession[_MaskArray]:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _predict_current(self, *, expose_geometry: bool) -> _PendingFrame:
        self._require_open()
        if self._pending is not None:
            raise RuntimeError("commit the pending live frame before predicting again")
        if not self._prompted:
            raise RuntimeError("prompt the first live frame before tracking")
        if self._next_frame == self._state["num_frames"]:
            raise RuntimeError("submit the next live frame before predicting")
        iterator = self._predictor.propagate_in_video_predictions(
            self._state, start_frame_idx=self._next_frame, max_frame_num_to_track=0,
            show_progress=False, expose_geometry=expose_geometry,
        )
        try:
            prediction = next(iterator)
        except BaseException:
            try:
                iterator.close()
            finally:
                self.close()
            raise
        pending = _PendingFrame(iterator, prediction)
        self._pending = pending
        return pending

    def _commit_pending(
        self, pending: _PendingFrame, *, geometry_mask_delta: torch.Tensor | None = None,
    ) -> CommittedVideoFrame:
        try:
            result = self._predictor.commit_video_frame(
                self._state, pending.prediction, geometry_mask_delta=geometry_mask_delta,
            )
        except BaseException:
            self.close()
            raise
        self._pending = None
        self._next_frame += 1
        pending.iterator.close()
        return result

    def _commit_current(self) -> LiveMaskResult[_MaskArray]:
        frame = self._require_open()
        pending = self._predict_current(expose_geometry=False)
        committed = self._commit_pending(pending)
        masks = (committed.mask_logits > 0).squeeze(1)
        output: torch.Tensor | NDArray[np.bool_] = masks
        if self._mask_output == "numpy":
            # Transfer directly into NumPy-owned storage. The blocking copy
            # makes the array ready for CPU readers when the call returns.
            cpu_masks = np.empty(masks.shape, dtype=np.bool_)
            torch.from_numpy(cpu_masks).copy_(masks)
            output = cpu_masks
        return LiveMaskResult(
            processed_index=committed.frame_idx,
            decoded_sequence=frame.decoded_sequence,
            presentation_time_seconds=frame.presentation_time_seconds,
            receive_to_mask_seconds=time.monotonic() - frame.received_at_monotonic,
            object_ids=committed.object_ids,
            masks=cast(_MaskArray, output),
        )

    def _require_open(self) -> LiveFrame:
        frame = self._current_frame
        if frame is None:
            raise RuntimeError("live video session is closed")
        return frame

    def _require_unprompted(self) -> LiveFrame:
        frame = self._require_open()
        if self._prompted:
            raise RuntimeError("live video session already has its initial prompt")
        return frame


class LivePromptPreview:
    """Compute independent prompt revisions on one frozen frame."""

    def __init__(
        self,
        predictor: SAM2VideoPredictor,
        frame: LiveFrame,
        *,
        offload_state_to_cpu: bool = True,
        enable_gpu_frame_staging: bool = False,
    ) -> None:
        self._session = LiveVideoSession(
            predictor,
            frame,
            offload_state_to_cpu=offload_state_to_cpu,
            enable_gpu_frame_staging=enable_gpu_frame_staging,
            _preserve_first_frame_features=True,
        )

    @torch.inference_mode()
    def preview_points(
        self,
        points: NDArray[np.float32],
        *,
        labels: NDArray[np.int32] | None = None,
        obj_id: int = 1,
    ) -> NDArray[np.bool_]:
        """Return a full-resolution mask for the complete revised point list."""
        session = self._session
        frame = session._require_open()
        coords, labels = _prompt_arrays(points, labels, allow_empty=True)
        predictor = session._predictor
        predictor.reset_state(session._state)
        if not len(coords):
            frame_hw = frame.rgb.shape[:2] if isinstance(frame, CapturedRgbFrame) else frame.bgr.shape[:2]
            return np.zeros(frame_hw, dtype=np.bool_)
        _, _, logits = predictor.add_new_points_or_box(
            inference_state=session._state, frame_idx=0, obj_id=obj_id,
            points=coords, labels=labels, tracking_projection=True,
        )
        return (logits[0, 0] > 0).cpu().numpy()

    def close(self) -> None:
        """Release the frozen frame and cached image features."""
        self._session.close()

    def __enter__(self) -> LivePromptPreview:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
