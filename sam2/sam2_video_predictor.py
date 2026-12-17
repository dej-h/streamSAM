# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Final, Generator, Iterator, Literal

import torch

from sam2.modeling.sam2_base import NO_OBJ_SCORE, SAM2Base
from sam2.utils.geometry_delta import add_geometry_delta
from sam2.utils.forward_history import (
    ForwardHistoryPolicy, ForwardHistoryRetention, ForwardHistoryStats, discard_before, discard_oldest_excess,
)
from sam2.utils.gpu_frame_stager import (
    DEFAULT_GPU_STAGING_SLOT_COUNT,
    GpuFrameLease,
    GpuFrameStager,
)
from sam2.utils.gpu_image_feature_pipeline import (
    EncodedImageFeature,
    GpuImageFeaturePipeline,
)
from sam2.utils.gpu_stage_profiler import GpuStageProfiler
from sam2.utils.misc import concat_points, fill_holes_in_mask_scores
from sam2.utils.video_stream import (
    FrameLoadingMode,
    FrameSource,
    LiveVideoFrameSource,
    RgbFrameSource,
    SequentialMp4FrameSource,
    create_video_frame_source,
    validate_frame_source,
)

from tqdm import tqdm


# Full pipeline compilation creates one memory-attention graph for the first tracked
# frame and a second graph once object-pointer memory is present. Launching the image
# encoder from another Python thread during those cold compiles can deadlock Inductor.
FULL_PIPELINE_CONCURRENCY_WARMUP_FRAMES: Final = 2

FrameOutputValue = torch.Tensor | list[torch.Tensor] | None
FrameOutput = dict[str, FrameOutputValue]
FrameStorageKey = Literal["cond_frame_outputs", "non_cond_frame_outputs"]


def _store_inference_tensor(tensor: torch.Tensor, storage_device: torch.device | str) -> torch.Tensor:
    """Publish storage tensors ready for immediate use on their destination.

    CPU consumers include prompt consolidation and public score clones. They
    cannot observe CUDA stream ordering, so a device-to-host copy must finish
    before returning. GPU consumers retain the existing asynchronous transfers.
    """
    destination = storage_device if isinstance(storage_device, torch.device) else torch.device(storage_device)
    if tensor.device == destination:
        return tensor
    return tensor.to(destination, non_blocking=destination.type != "cpu")


@dataclass(frozen=True)
class VideoFramePrediction:
    """A frame prediction that has not yet been committed to SAM2 memory.

    ``mask_logits`` are resized to the original video dimensions. Call
    :meth:`SAM2VideoPredictor.commit_video_frame` before requesting the next
    prediction. Passing replacement logits to that method changes both the
    emitted mask and the memory consumed by subsequent frames.

    ``memory_mask_logits`` exposes a copy of the native memory-encoder input
    for an ordinary tracked frame, or ``None`` for an already encoded prompt.
    ``geometry_mask_delta`` adds evidence to this native representation without
    classifying it as a user prompt. ``object_score_logits`` is the unchanged
    model presence estimate, available to a visibility-aware controller.
    """

    frame_idx: int
    object_ids: tuple[int, ...]
    mask_logits: torch.Tensor
    _commit_token: object = field(repr=False, compare=False)
    memory_mask_logits: torch.Tensor | None = field(default=None, repr=False)
    object_score_logits: torch.Tensor | None = field(default=None, repr=False)


@dataclass(frozen=True)
class CommittedVideoFrame:
    """A frame whose selected mask has been encoded into SAM2 memory."""

    frame_idx: int
    object_ids: tuple[int, ...]
    mask_logits: torch.Tensor


@dataclass
class _PendingVideoFrameCommit:
    token: object
    frame_idx: int
    object_ids: tuple[int, ...]
    storage_key: FrameStorageKey
    current_out: FrameOutput
    pred_masks_high_res: torch.Tensor | None
    memory_already_encoded: bool
    reverse: bool
    alternates: dict[object, "_PendingVideoFrameCommit"] = field(default_factory=dict)
    reprompted_obj_idx: int | None = None


def _memory_before(output_dict, frame_idx: int, reverse: bool):
    """Return the stored outputs of frames that precede ``frame_idx`` in tracking order."""
    return {
        storage_key: {
            t: out
            for t, out in outputs.items()
            if (t > frame_idx if reverse else t < frame_idx)
        }
        for storage_key, outputs in output_dict.items()
    }


class SAM2VideoPredictor(SAM2Base):
    """The predictor class to handle user interactions and manage inference states."""

    def __init__(
        self,
        fill_hole_area=0,
        # whether to apply non-overlapping constraints on the output object masks
        non_overlap_masks=False,
        # whether to clear non-conditioning memory of the surrounding frames (which may contain outdated information) after adding correction clicks;
        # note that this would only apply to *single-object tracking* unless `clear_non_cond_mem_for_multi_obj` is also set to True)
        clear_non_cond_mem_around_input=False,
        # whether to also clear non-conditioning memory of the surrounding frames (only effective when `clear_non_cond_mem_around_input` is True).
        clear_non_cond_mem_for_multi_obj=False,
        # if `add_all_frames_to_correct_as_cond` is True, we also append to the conditioning frame list any frame that receives a later correction click
        # if `add_all_frames_to_correct_as_cond` is False, we conditioning frame list to only use those initial conditioning frames
        add_all_frames_to_correct_as_cond=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.fill_hole_area = fill_hole_area
        self.non_overlap_masks = non_overlap_masks
        self.clear_non_cond_mem_around_input = clear_non_cond_mem_around_input
        self.clear_non_cond_mem_for_multi_obj = clear_non_cond_mem_for_multi_obj
        self.add_all_frames_to_correct_as_cond = add_all_frames_to_correct_as_cond

    @torch.inference_mode()
    def init_state(
        self,
        video_path: str | bytes | None = None,
        offload_video_to_cpu: bool = False,
        offload_state_to_cpu: bool = False,
        async_loading_frames: bool = False,
        frame_loading: FrameLoadingMode = "eager",
        frame_buffer_size: int = 4,
        enable_gpu_frame_staging: bool = True,
        gpu_frame_staging_slots: int = DEFAULT_GPU_STAGING_SLOT_COUNT,
        enable_concurrent_image_encoder: bool = False,
        gpu_stage_profiler: GpuStageProfiler | None = None,
        retain_original_frames: bool = False,
        *,
        frame_source: FrameSource | None = None,
        preserve_first_frame_features: bool = False,
    ):
        """Initialize from exactly one video path or normalized frame source.

        Once exclusive input validation succeeds, the predictor owns the source
        and closes it on initialization failure or ``close_video_source``.
        Caller-owned backing storage must outlive the source. Set
        ``retain_original_frames`` for an ordered annotation pass on a lazy MP4.
        The caller must consume one original for each prediction.
        """
        if (video_path is None) == (frame_source is None):
            raise ValueError("provide exactly one of video_path and frame_source")
        inference_state = {"frame_source": frame_source}
        with contextlib.ExitStack() as cleanup:
            cleanup.callback(self.close_video_source, inference_state)
            if retain_original_frames and (
                enable_concurrent_image_encoder or frame_source is not None
            ):
                raise ValueError(
                    "retaining original frames requires a video path and sequential image encoding"
                )
            compute_device = self.device  # device of the model
            if frame_loading == "lazy":
                offload_video_to_cpu = True
            if frame_source is None:
                assert video_path is not None
                frame_source = create_video_frame_source(
                    video_path=video_path,
                    image_size=self.image_size,
                    offload_video_to_cpu=offload_video_to_cpu,
                    loading_mode=frame_loading,
                    buffer_capacity=frame_buffer_size,
                    async_loading_frames=async_loading_frames,
                    retain_original_frames=retain_original_frames,
                    compute_device=compute_device,
                )
            inference_state["frame_source"] = frame_source
            validate_frame_source(frame_source, self.image_size)
            inference_state["images"] = frame_source
            inference_state["frame_source"] = frame_source
            inference_state["num_frames"] = len(frame_source)
            # whether to offload the video frames to CPU memory
            # turning on this option saves the GPU memory with only a very small overhead
            inference_state["offload_video_to_cpu"] = offload_video_to_cpu
            # whether to offload the inference state to CPU memory
            # turning on this option saves the GPU memory at the cost of a lower tracking fps
            # (e.g. in a test case of 768x768 model, fps dropped from 27 to 24 when tracking one object
            # and from 24 to 21 when tracking two objects)
            inference_state["offload_state_to_cpu"] = offload_state_to_cpu
            # the original video height and width, used for resizing final output scores
            inference_state["video_height"] = frame_source.metadata.video_height
            inference_state["video_width"] = frame_source.metadata.video_width
            inference_state["device"] = compute_device
            inference_state["frame_stager"] = (
                GpuFrameStager(
                    frame_source=frame_source,
                    device=compute_device,
                    slot_count=gpu_frame_staging_slots,
                )
                if frame_loading == "lazy"
                and enable_gpu_frame_staging
                and compute_device.type == "cuda"
                else None
            )
            inference_state["active_frame_lease"] = None
            inference_state["pending_frame_commit"] = None
            inference_state["gpu_stage_profiler"] = gpu_stage_profiler
            if offload_state_to_cpu:
                inference_state["storage_device"] = torch.device("cpu")
            else:
                inference_state["storage_device"] = compute_device
            # inputs on each frame
            inference_state["point_inputs_per_obj"] = {}
            inference_state["mask_inputs_per_obj"] = {}
            # visual features on a small number of recently visited frames for quick interactions
            inference_state["cached_features"] = {}
            # values that don't change across frames (so we only need to hold one copy of them)
            inference_state["constants"] = {}
            # mapping between client-side object id and model-side object index
            inference_state["obj_id_to_idx"] = OrderedDict()
            inference_state["obj_idx_to_id"] = OrderedDict()
            inference_state["obj_ids"] = []
            # A storage to hold the model's tracking results and states on each frame
            inference_state["output_dict"] = {
                "cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
                "non_cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
            }
            # Slice (view) of each object tracking results, sharing the same memory with "output_dict"
            inference_state["output_dict_per_obj"] = {}
            # A temporary storage to hold new outputs when user interact with a frame
            # to add clicks or mask (it's merged into "output_dict" before propagation starts)
            inference_state["temp_output_dict_per_obj"] = {}
            # Frames that already holds consolidated outputs from click or mask inputs
            # (we directly use their consolidated outputs during tracking)
            inference_state["consolidated_frame_inds"] = {
                "cond_frame_outputs": set(),  # set containing frame indices
                "non_cond_frame_outputs": set(),  # set containing frame indices
            }
            # metadata for each tracking frame (e.g. which direction it's tracked)
            inference_state["tracking_has_started"] = False
            inference_state["frames_already_tracked"] = {}
            if enable_concurrent_image_encoder:
                if not isinstance(inference_state["frame_stager"], GpuFrameStager):
                    raise ValueError(
                        "concurrent image encoding requires lazy CUDA frame staging"
                    )
                inference_state["feature_pipeline"] = GpuImageFeaturePipeline(
                    producer=lambda frame_idx: self._encode_image_feature(
                        inference_state,
                        frame_idx,
                        preserve_compiled_outputs=True,
                    ),
                    frame_count=inference_state["num_frames"],
                    device=compute_device,
                    autocast_enabled=torch.is_autocast_enabled("cuda"),
                    autocast_dtype=torch.get_autocast_dtype("cuda"),
                    profiler=gpu_stage_profiler,
                )
            else:
                inference_state["feature_pipeline"] = None
            inference_state["concurrent_encoder_warmup_frames_remaining"] = (
                FULL_PIPELINE_CONCURRENCY_WARMUP_FRAMES
                if enable_concurrent_image_encoder
                and self.compile_video_pipeline_enabled
                else 0
            )
            # Warm up the visual backbone and cache the image feature on frame 0
            if preserve_first_frame_features:
                self._get_image_feature(
                    inference_state, frame_idx=0, batch_size=1, preserve_compiled_outputs=True
                )
            else:
                self._get_image_feature(inference_state, frame_idx=0, batch_size=1)
            cleanup.pop_all()
            return inference_state

    def init_live_state(
        self,
        frame_source: LiveVideoFrameSource,
        *,
        offload_state_to_cpu: bool = True,
        enable_gpu_frame_staging: bool = True,
        gpu_frame_staging_slots: int = DEFAULT_GPU_STAGING_SLOT_COUNT,
        preserve_first_frame_features: bool = False,
    ):
        """Initialize from a source that grows one accepted frame at a time.

        The caller updates the processed frame count before each single-frame
        propagation. The fixed-length image feature pipeline remains disabled.
        """
        return self.init_state(
            frame_source=frame_source,
            offload_state_to_cpu=offload_state_to_cpu,
            frame_loading="lazy",
            enable_gpu_frame_staging=enable_gpu_frame_staging,
            gpu_frame_staging_slots=gpu_frame_staging_slots,
            preserve_first_frame_features=preserve_first_frame_features,
        )

    @staticmethod
    def _forward_retention(inference_state) -> ForwardHistoryRetention | None:
        retention = inference_state.get("forward_history_retention")
        if retention is not None and not isinstance(retention, ForwardHistoryRetention):
            raise TypeError("invalid forward history state")
        return retention

    def _forward_policy(self, max_objects: int) -> ForwardHistoryPolicy:
        if self.training:
            raise ValueError("forward history retention requires evaluation mode")
        return ForwardHistoryPolicy(self.num_maskmem, self.memory_temporal_stride_for_eval,
                                    self.use_obj_ptrs_in_encoder, self.max_obj_ptrs_in_encoder, max_objects)

    def enable_forward_history(self, inference_state, *, max_objects: int = 1) -> None:
        """Enable bounded forward tracking before adding initial frame-zero prompts.

        The default interactive/reverse API remains unbounded. This policy pins
        frame zero and retains a suffix covering both memory selectors. Reset
        clears the tracking cursor while retaining the configured policy.
        """
        if (inference_state["tracking_has_started"] or inference_state["obj_ids"]
                or inference_state.get("pending_frame_commit") is not None
                or self._forward_retention(inference_state) is not None):
            raise RuntimeError("enable forward history once on a fresh state before prompting")
        inference_state["forward_history_retention"] = ForwardHistoryRetention(self._forward_policy(max_objects))

    def _validate_forward_prompt(self, inference_state, frame_idx: int, obj_id: int) -> None:
        retention = self._forward_retention(inference_state)
        if retention is None:
            return
        if frame_idx != 0 or inference_state["tracking_has_started"]:
            raise ValueError("bounded forward history permits only initial frame-zero prompts")
        if obj_id not in inference_state["obj_id_to_idx"] and len(inference_state["obj_ids"]) >= retention.policy.max_objects:
            raise ValueError("prompt exceeds bounded forward object capacity")

    def forward_history_stats(self, inference_state) -> ForwardHistoryStats | None:
        """Report retained outputs after commits; one pending frame is additional."""
        retention = self._forward_retention(inference_state)
        if retention is None:
            return None
        output = inference_state["output_dict"]
        return ForwardHistoryStats(
            retention.policy.non_conditioning_capacity, retention.policy.max_objects,
            retention.last_committed_frame + 1, retention.evicted_frames,
            len(output["cond_frame_outputs"]), len(output["non_cond_frame_outputs"]),
            len(inference_state["frames_already_tracked"]), retention.maximum_non_conditioning_frames)

    def _retain_forward_history(self, inference_state, frame_idx: int) -> None:
        retention = self._forward_retention(inference_state)
        if retention is None:
            return
        cutoff = retention.policy.cutoff_after(frame_idx)
        if bool(inference_state.get("select_available_non_cond_memories", False)):
            capacity = retention.policy.non_conditioning_capacity
            retention.evicted_frames += discard_oldest_excess(
                inference_state["output_dict"]["non_cond_frame_outputs"], capacity
            )
            for output in inference_state["output_dict_per_obj"].values():
                discard_oldest_excess(output["non_cond_frame_outputs"], capacity)
        else:
            retention.evicted_frames += discard_before(inference_state["output_dict"]["non_cond_frame_outputs"], cutoff)
            for output in inference_state["output_dict_per_obj"].values():
                discard_before(output["non_cond_frame_outputs"], cutoff)
        discard_before(inference_state["frames_already_tracked"], cutoff, pin_zero=True)
        retention.last_committed_frame = frame_idx
        retention.maximum_non_conditioning_frames = max(
            retention.maximum_non_conditioning_frames, len(inference_state["output_dict"]["non_cond_frame_outputs"]))

    def start_sequential_annotation(
        self, inference_state: dict[str, object]
    ) -> SequentialMp4FrameSource:
        """Prepare the shared decoder for an annotation pass starting at frame zero."""
        frame_source = inference_state.get("frame_source")
        if not isinstance(frame_source, SequentialMp4FrameSource):
            raise ValueError("sequential annotation requires a lazy video source")
        frame_stager = inference_state.get("frame_stager")
        if isinstance(frame_stager, GpuFrameStager):
            frame_stager.restart_forward_prefetch(frame_source.rewind_original_frames)
        else:
            frame_source.rewind_original_frames()
        return frame_source

    def close_video_source(self, inference_state) -> None:
        """Attempt every cleanup, even if an earlier CUDA cleanup fails."""
        with contextlib.ExitStack() as cleanup:
            # Register in reverse dependency order: stop feature production,
            # release its active lease, then close staging and CPU decoding.
            close_frame_source = getattr(inference_state.get("frame_source"), "close", None)
            if callable(close_frame_source):
                cleanup.callback(close_frame_source)
            frame_stager = inference_state.get("frame_stager")
            if isinstance(frame_stager, GpuFrameStager):
                cleanup.callback(frame_stager.close)
            active_frame_lease = inference_state.get("active_frame_lease")
            if isinstance(active_frame_lease, GpuFrameLease):
                cleanup.callback(inference_state.__setitem__, "active_frame_lease", None)
                cleanup.callback(active_frame_lease.release)
            feature_pipeline = inference_state.get("feature_pipeline")
            if isinstance(feature_pipeline, GpuImageFeaturePipeline):
                cleanup.callback(feature_pipeline.close)

    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs) -> "SAM2VideoPredictor":
        """
        Load a pretrained model from the Hugging Face hub.

        Arguments:
          model_id (str): The Hugging Face repository ID.
          **kwargs: Additional arguments to pass to the model constructor.

        Returns:
          (SAM2VideoPredictor): The loaded model.
        """
        from sam2.build_sam import build_sam2_video_predictor_hf

        sam_model = build_sam2_video_predictor_hf(model_id, **kwargs)
        return sam_model

    def _obj_id_to_idx(self, inference_state, obj_id):
        """Map client-side object id to model-side object index."""
        obj_idx = inference_state["obj_id_to_idx"].get(obj_id, None)
        if obj_idx is not None:
            return obj_idx

        # This is a new object id not sent to the server before. We only allow adding
        # new objects *before* the tracking starts.
        allow_new_object = not inference_state["tracking_has_started"]
        if allow_new_object:
            # get the next object slot
            obj_idx = len(inference_state["obj_id_to_idx"])
            inference_state["obj_id_to_idx"][obj_id] = obj_idx
            inference_state["obj_idx_to_id"][obj_idx] = obj_id
            inference_state["obj_ids"] = list(inference_state["obj_id_to_idx"])
            # set up input and output structures for this object
            inference_state["point_inputs_per_obj"][obj_idx] = {}
            inference_state["mask_inputs_per_obj"][obj_idx] = {}
            inference_state["output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
                "non_cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
            }
            inference_state["temp_output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
                "non_cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
            }
            return obj_idx
        else:
            raise RuntimeError(
                f"Cannot add new object id {obj_id} after tracking starts. "
                f"All existing object ids: {inference_state['obj_ids']}. "
                f"Please call 'reset_state' to restart from scratch."
            )

    def _obj_idx_to_id(self, inference_state, obj_idx):
        """Map model-side object index to client-side object id."""
        return inference_state["obj_idx_to_id"][obj_idx]

    def _get_obj_num(self, inference_state):
        """Get the total number of unique object ids received so far in this session."""
        return len(inference_state["obj_idx_to_id"])

    @torch.inference_mode()
    def add_new_points_or_box(
        self,
        inference_state,
        frame_idx,
        obj_id,
        points=None,
        labels=None,
        clear_old_points=True,
        normalize_coords=True,
        box=None,
        *,
        tracking_projection: bool = False,
    ):
        """Add new points to a frame.

        A frozen-frame preview can request the same final projection used by
        tracking while keeping the prompt output out of temporal memory.
        """
        self._validate_forward_prompt(inference_state, frame_idx, obj_id)
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)
        point_inputs_per_frame = inference_state["point_inputs_per_obj"][obj_idx]
        mask_inputs_per_frame = inference_state["mask_inputs_per_obj"][obj_idx]

        if (points is not None) != (labels is not None):
            raise ValueError("points and labels must be provided together")
        if points is None and box is None:
            raise ValueError("at least one of points or box must be provided as input")

        if points is None:
            points = torch.zeros(0, 2, dtype=torch.float32)
        elif not isinstance(points, torch.Tensor):
            points = torch.tensor(points, dtype=torch.float32)
        if labels is None:
            labels = torch.zeros(0, dtype=torch.int32)
        elif not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels, dtype=torch.int32)
        if points.dim() == 2:
            points = points.unsqueeze(0)  # add batch dimension
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)  # add batch dimension

        # If `box` is provided, we add it as the first two points with labels 2 and 3
        # along with the user-provided points (consistent with how SAM 2 is trained).
        if box is not None:
            if not clear_old_points:
                raise ValueError(
                    "cannot add box without clearing old points, since "
                    "box prompt must be provided before any point prompt "
                    "(please use clear_old_points=True instead)"
                )
            if inference_state["tracking_has_started"]:
                warnings.warn(
                    "You are adding a box after tracking starts. SAM 2 may not always be "
                    "able to incorporate a box prompt for *refinement*. If you intend to "
                    "use box prompt as an *initial* input before tracking, please call "
                    "'reset_state' on the inference state to restart from scratch.",
                    category=UserWarning,
                    stacklevel=2,
                )
            if not isinstance(box, torch.Tensor):
                box = torch.tensor(box, dtype=torch.float32, device=points.device)
            box_coords = box.reshape(1, 2, 2)
            box_labels = torch.tensor([2, 3], dtype=torch.int32, device=labels.device)
            box_labels = box_labels.reshape(1, 2)
            points = torch.cat([box_coords, points], dim=1)
            labels = torch.cat([box_labels, labels], dim=1)

        if normalize_coords:
            video_H = inference_state["video_height"]
            video_W = inference_state["video_width"]
            points = points / torch.tensor([video_W, video_H]).to(points.device)
        # scale the (normalized) coordinates by the model's internal image size
        points = points * self.image_size
        points = points.to(inference_state["device"])
        labels = labels.to(inference_state["device"])

        if not clear_old_points:
            point_inputs = point_inputs_per_frame.get(frame_idx, None)
        else:
            point_inputs = None
        point_inputs = concat_points(point_inputs, points, labels)

        point_inputs_per_frame[frame_idx] = point_inputs
        mask_inputs_per_frame.pop(frame_idx, None)
        # If this frame hasn't been tracked before, we treat it as an initial conditioning
        # frame, meaning that the inputs points are to generate segments on this frame without
        # using any memory from other frames, like in SAM. Otherwise (if it has been tracked),
        # the input points will be used to correct the already tracked masks.
        is_init_cond_frame = frame_idx not in inference_state["frames_already_tracked"]
        # whether to track in reverse time order
        if is_init_cond_frame:
            reverse = False
        else:
            reverse = inference_state["frames_already_tracked"][frame_idx]["reverse"]
        obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
        obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][obj_idx]
        # Add a frame to conditioning output if it's an initial conditioning frame or
        # if the model sees all frames receiving clicks/mask as conditioning frames.
        is_cond = is_init_cond_frame or self.add_all_frames_to_correct_as_cond
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"

        # Get any previously predicted mask logits on this object and feed it along with
        # the new clicks into the SAM mask decoder.
        prev_sam_mask_logits = None
        # lookup temporary output dict first, which contains the most recent output
        # (if not found, then lookup conditioning and non-conditioning frame output)
        prev_out = obj_temp_output_dict[storage_key].get(frame_idx)
        if prev_out is None:
            prev_out = obj_output_dict["cond_frame_outputs"].get(frame_idx)
            if prev_out is None:
                prev_out = obj_output_dict["non_cond_frame_outputs"].get(frame_idx)

        if prev_out is not None and prev_out["pred_masks"] is not None:
            device = inference_state["device"]
            prev_sam_mask_logits = prev_out["pred_masks"].to(device, non_blocking=True)
            # Clamp the scale of prev_sam_mask_logits to avoid rare numerical issues.
            prev_sam_mask_logits = torch.clamp(prev_sam_mask_logits, -32.0, 32.0)
        current_out, _ = self._run_single_frame_inference(
            inference_state=inference_state,
            output_dict=obj_output_dict,  # run on the slice of a single object
            frame_idx=frame_idx,
            batch_size=1,  # run on the slice of a single object
            is_init_cond_frame=is_init_cond_frame,
            point_inputs=point_inputs,
            mask_inputs=None,
            reverse=reverse,
            # Skip the memory encoder when adding clicks or mask. We execute the memory encoder
            # at the beginning of `propagate_in_video` (after user finalize their clicks). This
            # allows us to enforce non-overlapping constraints on all objects before encoding
            # them into memory.
            run_mem_encoder=False,
            prev_sam_mask_logits=prev_sam_mask_logits,
        )
        # Add the output to the output dict (to be used as future memory)
        obj_temp_output_dict[storage_key][frame_idx] = current_out

        # Resize the output mask to the original video resolution
        obj_ids = inference_state["obj_ids"]
        consolidated_out = self._consolidate_temp_output_across_obj(
            inference_state,
            frame_idx,
            is_cond=is_cond,
            run_mem_encoder=False,
            consolidate_at_video_res=not tracking_projection,
        )
        projected_key = "pred_masks" if tracking_projection else "pred_masks_video_res"
        _, video_res_masks = self._get_orig_video_res_output(
            inference_state, consolidated_out[projected_key]
        )
        return frame_idx, obj_ids, video_res_masks

    def add_new_points(self, *args, **kwargs):
        """Deprecated method. Please use `add_new_points_or_box` instead."""
        return self.add_new_points_or_box(*args, **kwargs)

    @torch.inference_mode()
    def add_new_mask(
        self,
        inference_state,
        frame_idx,
        obj_id,
        mask,
    ):
        """Add new mask to a frame."""
        self._validate_forward_prompt(inference_state, frame_idx, obj_id)
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)
        point_inputs_per_frame = inference_state["point_inputs_per_obj"][obj_idx]
        mask_inputs_per_frame = inference_state["mask_inputs_per_obj"][obj_idx]

        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.bool)
        assert mask.dim() == 2
        mask_H, mask_W = mask.shape
        mask_inputs_orig = mask[None, None]  # add batch and channel dimension
        mask_inputs_orig = mask_inputs_orig.float().to(inference_state["device"])

        # resize the mask if it doesn't match the model's image size
        if mask_H != self.image_size or mask_W != self.image_size:
            mask_inputs = torch.nn.functional.interpolate(
                mask_inputs_orig,
                size=(self.image_size, self.image_size),
                align_corners=False,
                mode="bilinear",
                antialias=True,  # use antialias for downsampling
            )
            mask_inputs = (mask_inputs >= 0.5).float()
        else:
            mask_inputs = mask_inputs_orig

        mask_inputs_per_frame[frame_idx] = mask_inputs
        point_inputs_per_frame.pop(frame_idx, None)
        # If this frame hasn't been tracked before, we treat it as an initial conditioning
        # frame, meaning that the inputs points are to generate segments on this frame without
        # using any memory from other frames, like in SAM. Otherwise (if it has been tracked),
        # the input points will be used to correct the already tracked masks.
        is_init_cond_frame = frame_idx not in inference_state["frames_already_tracked"]
        # whether to track in reverse time order
        if is_init_cond_frame:
            reverse = False
        else:
            reverse = inference_state["frames_already_tracked"][frame_idx]["reverse"]
        obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
        obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][obj_idx]
        # Add a frame to conditioning output if it's an initial conditioning frame or
        # if the model sees all frames receiving clicks/mask as conditioning frames.
        is_cond = is_init_cond_frame or self.add_all_frames_to_correct_as_cond
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"

        current_out, _ = self._run_single_frame_inference(
            inference_state=inference_state,
            output_dict=obj_output_dict,  # run on the slice of a single object
            frame_idx=frame_idx,
            batch_size=1,  # run on the slice of a single object
            is_init_cond_frame=is_init_cond_frame,
            point_inputs=None,
            mask_inputs=mask_inputs,
            reverse=reverse,
            # Skip the memory encoder when adding clicks or mask. We execute the memory encoder
            # at the beginning of `propagate_in_video` (after user finalize their clicks). This
            # allows us to enforce non-overlapping constraints on all objects before encoding
            # them into memory.
            run_mem_encoder=False,
        )
        # Add the output to the output dict (to be used as future memory)
        obj_temp_output_dict[storage_key][frame_idx] = current_out

        # Resize the output mask to the original video resolution
        obj_ids = inference_state["obj_ids"]
        consolidated_out = self._consolidate_temp_output_across_obj(
            inference_state,
            frame_idx,
            is_cond=is_cond,
            run_mem_encoder=False,
            consolidate_at_video_res=True,
        )
        _, video_res_masks = self._get_orig_video_res_output(
            inference_state, consolidated_out["pred_masks_video_res"]
        )
        return frame_idx, obj_ids, video_res_masks

    def _get_orig_video_res_output(self, inference_state, any_res_masks):
        """
        Resize the object scores to the original video resolution (video_res_masks)
        and apply non-overlapping constraints for final output.
        """
        device = inference_state["device"]
        video_H = inference_state["video_height"]
        video_W = inference_state["video_width"]
        any_res_masks = any_res_masks.to(device, non_blocking=True)
        if any_res_masks.shape[-2:] == (video_H, video_W):
            video_res_masks = any_res_masks
        else:
            video_res_masks = torch.nn.functional.interpolate(
                any_res_masks,
                size=(video_H, video_W),
                mode="bilinear",
                align_corners=False,
            )
        if self.non_overlap_masks:
            video_res_masks = self._apply_non_overlapping_constraints(video_res_masks)
        return any_res_masks, video_res_masks

    def _consolidate_temp_output_across_obj(
        self,
        inference_state,
        frame_idx,
        is_cond,
        run_mem_encoder,
        consolidate_at_video_res=False,
    ):
        """
        Consolidate the per-object temporary outputs in `temp_output_dict_per_obj` on
        a frame into a single output for all objects, including
        1) fill any missing objects either from `output_dict_per_obj` (if they exist in
           `output_dict_per_obj` for this frame) or leave them as placeholder values
           (if they don't exist in `output_dict_per_obj` for this frame);
        2) if specified, rerun memory encoder after apply non-overlapping constraints
           on the object scores.
        """
        batch_size = self._get_obj_num(inference_state)
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"
        # Optionally, we allow consolidating the temporary outputs at the original
        # video resolution (to provide a better editing experience for mask prompts).
        if consolidate_at_video_res:
            assert not run_mem_encoder, "memory encoder cannot run at video resolution"
            consolidated_H = inference_state["video_height"]
            consolidated_W = inference_state["video_width"]
            consolidated_mask_key = "pred_masks_video_res"
        else:
            consolidated_H = consolidated_W = self.image_size // 4
            consolidated_mask_key = "pred_masks"

        # Initialize `consolidated_out`. Its "maskmem_features" and "maskmem_pos_enc"
        # will be added when rerunning the memory encoder after applying non-overlapping
        # constraints to object scores. Its "pred_masks" are prefilled with a large
        # negative value (NO_OBJ_SCORE) to represent missing objects.
        consolidated_out = {
            "maskmem_features": None,
            "maskmem_pos_enc": None,
            consolidated_mask_key: torch.full(
                size=(batch_size, 1, consolidated_H, consolidated_W),
                fill_value=NO_OBJ_SCORE,
                dtype=torch.float32,
                device=inference_state["storage_device"],
            ),
            "obj_ptr": torch.full(
                size=(batch_size, self.hidden_dim),
                fill_value=NO_OBJ_SCORE,
                dtype=torch.float32,
                device=inference_state["device"],
            ),
            "object_score_logits": torch.full(
                size=(batch_size, 1),
                # default to 10.0 for object_score_logits, i.e. assuming the object is
                # present as sigmoid(10)=1, same as in `predict_masks` of `MaskDecoder`
                fill_value=10.0,
                dtype=torch.float32,
                device=inference_state["device"],
            ),
        }
        empty_mask_ptr = None
        for obj_idx in range(batch_size):
            obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][obj_idx]
            obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
            out = obj_temp_output_dict[storage_key].get(frame_idx, None)
            # If the object doesn't appear in "temp_output_dict_per_obj" on this frame,
            # we fall back and look up its previous output in "output_dict_per_obj".
            # We look up both "cond_frame_outputs" and "non_cond_frame_outputs" in
            # "output_dict_per_obj" to find a previous output for this object.
            if out is None:
                out = obj_output_dict["cond_frame_outputs"].get(frame_idx, None)
            if out is None:
                out = obj_output_dict["non_cond_frame_outputs"].get(frame_idx, None)
            # If the object doesn't appear in "output_dict_per_obj" either, we skip it
            # and leave its mask scores to the default scores (i.e. the NO_OBJ_SCORE
            # placeholder above) and set its object pointer to be a dummy pointer.
            if out is None:
                # Fill in dummy object pointers for those objects without any inputs or
                # tracking outcomes on this frame (only do it under `run_mem_encoder=True`,
                # i.e. when we need to build the memory for tracking).
                if run_mem_encoder:
                    if empty_mask_ptr is None:
                        empty_mask_ptr = self._get_empty_mask_ptr(
                            inference_state, frame_idx
                        )
                    # fill object pointer with a dummy pointer (based on an empty mask)
                    consolidated_out["obj_ptr"][obj_idx : obj_idx + 1] = empty_mask_ptr
                continue
            # Add the temporary object output mask to consolidated output mask
            obj_mask = out["pred_masks"]
            consolidated_pred_masks = consolidated_out[consolidated_mask_key]
            if obj_mask.shape[-2:] == consolidated_pred_masks.shape[-2:]:
                consolidated_pred_masks[obj_idx : obj_idx + 1] = obj_mask
            else:
                # Resize first if temporary object mask has a different resolution
                resized_obj_mask = torch.nn.functional.interpolate(
                    obj_mask,
                    size=consolidated_pred_masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                consolidated_pred_masks[obj_idx : obj_idx + 1] = resized_obj_mask
            consolidated_out["obj_ptr"][obj_idx : obj_idx + 1] = out["obj_ptr"].to(
                inference_state["device"], non_blocking=True
            )
            consolidated_out["object_score_logits"][obj_idx : obj_idx + 1] = out[
                "object_score_logits"
            ].to(inference_state["device"], non_blocking=True)

        # Optionally, apply non-overlapping constraints on the consolidated scores
        # and rerun the memory encoder
        if run_mem_encoder:
            device = inference_state["device"]
            high_res_masks = torch.nn.functional.interpolate(
                consolidated_out["pred_masks"].to(device, non_blocking=True),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
            if self.non_overlap_masks_for_mem_enc:
                high_res_masks = self._apply_non_overlapping_constraints(high_res_masks)
            maskmem_features, maskmem_pos_enc = self._run_memory_encoder(
                inference_state=inference_state,
                frame_idx=frame_idx,
                batch_size=batch_size,
                high_res_masks=high_res_masks,
                object_score_logits=consolidated_out["object_score_logits"],
                is_mask_from_pts=True,  # these frames are what the user interacted with
            )
            consolidated_out["maskmem_features"] = maskmem_features
            consolidated_out["maskmem_pos_enc"] = maskmem_pos_enc

        return consolidated_out

    def _get_empty_mask_ptr(self, inference_state, frame_idx):
        """Get a dummy object pointer based on an empty mask on the current frame."""
        # A dummy (empty) mask with a single object
        batch_size = 1
        mask_inputs = torch.zeros(
            (batch_size, 1, self.image_size, self.image_size),
            dtype=torch.float32,
            device=inference_state["device"],
        )

        # Retrieve correct image features
        (
            _,
            _,
            current_vision_feats,
            current_vision_pos_embeds,
            feat_sizes,
        ) = self._get_image_feature(inference_state, frame_idx, batch_size)

        # Feed the empty mask and image feature above to get a dummy object pointer
        current_out = self.track_step(
            frame_idx=frame_idx,
            is_init_cond_frame=True,
            current_vision_feats=current_vision_feats,
            current_vision_pos_embeds=current_vision_pos_embeds,
            feat_sizes=feat_sizes,
            point_inputs=None,
            mask_inputs=mask_inputs,
            output_dict={},
            num_frames=inference_state["num_frames"],
            track_in_reverse=False,
            run_mem_encoder=False,
            prev_sam_mask_logits=None,
        )
        return current_out["obj_ptr"]

    @torch.inference_mode()
    def propagate_in_video_preflight(self, inference_state):
        """Prepare inference_state and consolidate temporary outputs before tracking."""
        temp_output_dict_per_obj = inference_state["temp_output_dict_per_obj"]
        if inference_state["tracking_has_started"] and not any(
            d["cond_frame_outputs"] or d["non_cond_frame_outputs"]
            for d in temp_output_dict_per_obj.values()
        ):
            return
        # Tracking has started and we don't allow adding new objects until session is reset.
        inference_state["tracking_has_started"] = True
        batch_size = self._get_obj_num(inference_state)

        # Consolidate per-object temporary outputs in "temp_output_dict_per_obj" and
        # add them into "output_dict".
        output_dict = inference_state["output_dict"]
        # "consolidated_frame_inds" contains indices of those frames where consolidated
        # temporary outputs have been added (either in this call or any previous calls
        # to `propagate_in_video_preflight`).
        consolidated_frame_inds = inference_state["consolidated_frame_inds"]
        for is_cond in [False, True]:
            # Separately consolidate conditioning and non-conditioning temp outputs
            storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"
            # Find all the frames that contain temporary outputs for any objects
            # (these should be the frames that have just received clicks for mask inputs
            # via `add_new_points_or_box` or `add_new_mask`)
            temp_frame_inds = set()
            for obj_temp_output_dict in temp_output_dict_per_obj.values():
                temp_frame_inds.update(obj_temp_output_dict[storage_key].keys())
            consolidated_frame_inds[storage_key].update(temp_frame_inds)
            # consolidate the temporary output across all objects on this frame
            for frame_idx in temp_frame_inds:
                consolidated_out = self._consolidate_temp_output_across_obj(
                    inference_state, frame_idx, is_cond=is_cond, run_mem_encoder=True
                )
                # merge them into "output_dict" and also create per-object slices
                output_dict[storage_key][frame_idx] = consolidated_out
                self._add_output_per_object(
                    inference_state, frame_idx, consolidated_out, storage_key
                )
                clear_non_cond_mem = self.clear_non_cond_mem_around_input and (
                    self.clear_non_cond_mem_for_multi_obj or batch_size <= 1
                )
                if clear_non_cond_mem:
                    # clear non-conditioning memory of the surrounding frames
                    self._clear_non_cond_mem_around_input(inference_state, frame_idx)

            # clear temporary outputs in `temp_output_dict_per_obj`
            for obj_temp_output_dict in temp_output_dict_per_obj.values():
                obj_temp_output_dict[storage_key].clear()

        # edge case: if an output is added to "cond_frame_outputs", we remove any prior
        # output on the same frame in "non_cond_frame_outputs"
        for frame_idx in output_dict["cond_frame_outputs"]:
            output_dict["non_cond_frame_outputs"].pop(frame_idx, None)
        for obj_output_dict in inference_state["output_dict_per_obj"].values():
            for frame_idx in obj_output_dict["cond_frame_outputs"]:
                obj_output_dict["non_cond_frame_outputs"].pop(frame_idx, None)
        for frame_idx in consolidated_frame_inds["cond_frame_outputs"]:
            assert frame_idx in output_dict["cond_frame_outputs"]
            consolidated_frame_inds["non_cond_frame_outputs"].discard(frame_idx)

        # Make sure that the frame indices in "consolidated_frame_inds" are exactly those frames
        # with either points or mask inputs (which should be true under a correct workflow).
        all_consolidated_frame_inds = (
            consolidated_frame_inds["cond_frame_outputs"]
            | consolidated_frame_inds["non_cond_frame_outputs"]
        )
        input_frames_inds = set()
        for point_inputs_per_frame in inference_state["point_inputs_per_obj"].values():
            input_frames_inds.update(point_inputs_per_frame.keys())
        for mask_inputs_per_frame in inference_state["mask_inputs_per_obj"].values():
            input_frames_inds.update(mask_inputs_per_frame.keys())
        assert all_consolidated_frame_inds == input_frames_inds

    @torch.inference_mode()
    def propagate_in_video(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ) -> Generator[tuple[int, list[int], torch.Tensor], None, None]:
        """Propagate and immediately commit each predicted mask unchanged."""
        predictions = self.propagate_in_video_predictions(
            inference_state=inference_state,
            start_frame_idx=start_frame_idx,
            max_frame_num_to_track=max_frame_num_to_track,
            reverse=reverse,
            expose_geometry=False,
        )
        try:
            for prediction in predictions:
                committed = self.commit_video_frame(inference_state, prediction)
                yield (
                    committed.frame_idx,
                    list(committed.object_ids),
                    committed.mask_logits,
                )
        finally:
            predictions.close()

    @torch.inference_mode()
    def propagate_in_video_predictions(
        self,
        inference_state,
        start_frame_idx: int | None = None,
        max_frame_num_to_track: int | None = None,
        reverse: bool = False,
        show_progress: bool = True,
        *,
        expose_geometry: bool = True,
    ) -> Generator[VideoFramePrediction, None, None]:
        """Yield each mask before it is committed to temporal memory.

        Exactly one prediction may be pending. The caller must pass it to
        :meth:`commit_video_frame` before advancing this iterator. This keeps
        the recurrent SAM2 state ordered while allowing a downstream system to
        inspect or replace a frame mask before the memory encoder consumes it.
        """
        if inference_state.get("pending_frame_commit") is not None:
            raise RuntimeError("a video frame is already awaiting commit")
        retention = self._forward_retention(inference_state)
        if retention is not None:
            if retention.policy != self._forward_policy(retention.policy.max_objects):
                raise RuntimeError("memory selector settings changed after retention was configured")
            if start_frame_idx is None:
                start_frame_idx = retention.last_committed_frame + 1
            retention.require_next(start_frame_idx, reverse)
        self.propagate_in_video_preflight(inference_state)

        output_dict = inference_state["output_dict"]
        consolidated_frame_inds = inference_state["consolidated_frame_inds"]
        obj_ids = inference_state["obj_ids"]
        num_frames = inference_state["num_frames"]
        batch_size = self._get_obj_num(inference_state)
        if len(output_dict["cond_frame_outputs"]) == 0:
            raise RuntimeError("No points are provided; please add points first")
        clear_non_cond_mem = self.clear_non_cond_mem_around_input and (
            self.clear_non_cond_mem_for_multi_obj or batch_size <= 1
        )

        # set start index, end index, and processing order
        if start_frame_idx is None:
            # default: start from the earliest frame with input points
            start_frame_idx = min(output_dict["cond_frame_outputs"])
        if max_frame_num_to_track is None:
            # default: track all the frames in the video
            max_frame_num_to_track = num_frames
        assert max_frame_num_to_track is not None
        if reverse:
            end_frame_idx = max(start_frame_idx - max_frame_num_to_track, 0)
            if start_frame_idx > 0:
                processing_order = range(start_frame_idx, end_frame_idx - 1, -1)
            else:
                processing_order = []  # skip reverse tracking if starting from frame 0
        else:
            end_frame_idx = min(
                start_frame_idx + max_frame_num_to_track, num_frames - 1
            )
            processing_order = range(start_frame_idx, end_frame_idx + 1)

        for frame_idx in tqdm(
            processing_order, desc="propagate in video", disable=not show_progress
        ):
            if retention is not None:
                if retention.policy != self._forward_policy(retention.policy.max_objects):
                    raise RuntimeError("memory selector settings changed after retention was configured")
                retention.require_next(frame_idx, reverse)
            # We skip those frames already in consolidated outputs (these are frames
            # that received input clicks or mask). Note that we cannot directly run
            # batched forward on them via `_run_single_frame_inference` because the
            # number of clicks on each object might be different.
            if frame_idx in consolidated_frame_inds["cond_frame_outputs"]:
                storage_key: FrameStorageKey = "cond_frame_outputs"
                current_out = output_dict[storage_key][frame_idx]
                pred_masks = current_out["pred_masks"]
                pred_masks_high_res = None
                memory_already_encoded = True
                if clear_non_cond_mem:
                    # clear non-conditioning memory of the surrounding frames
                    self._clear_non_cond_mem_around_input(inference_state, frame_idx)
            elif frame_idx in consolidated_frame_inds["non_cond_frame_outputs"]:
                storage_key = "non_cond_frame_outputs"
                current_out = output_dict[storage_key][frame_idx]
                pred_masks = current_out["pred_masks"]
                pred_masks_high_res = None
                memory_already_encoded = True
            else:
                storage_key = "non_cond_frame_outputs"
                current_out, pred_masks = self._run_single_frame_inference(
                    inference_state=inference_state,
                    output_dict=output_dict,
                    frame_idx=frame_idx,
                    batch_size=batch_size,
                    is_init_cond_frame=False,
                    point_inputs=None,
                    mask_inputs=None,
                    reverse=reverse,
                    run_mem_encoder=False,
                    prefetch_frame_idx=(frame_idx - 1 if reverse else frame_idx + 1),
                    retain_high_res_masks=True,
                )
                retained_high_res_masks = current_out.pop("pred_masks_high_res")
                if not isinstance(retained_high_res_masks, torch.Tensor):
                    raise TypeError("pending frame is missing high-resolution logits")
                pred_masks_high_res = retained_high_res_masks
                memory_already_encoded = False

            # Resize the output mask to the original video resolution (we directly use
            # the mask scores on GPU for output to avoid any CPU conversion in between)
            _, video_res_masks = self._get_orig_video_res_output(
                inference_state, pred_masks
            )
            token = object()
            object_ids = tuple(int(obj_id) for obj_id in obj_ids)
            pending = _PendingVideoFrameCommit(
                token=token,
                frame_idx=frame_idx,
                object_ids=object_ids,
                storage_key=storage_key,
                current_out=current_out,
                pred_masks_high_res=pred_masks_high_res,
                memory_already_encoded=memory_already_encoded,
                reverse=reverse,
            )
            inference_state["pending_frame_commit"] = pending
            object_score_logits = current_out["object_score_logits"]
            if not isinstance(object_score_logits, torch.Tensor):
                raise TypeError("pending frame has invalid object-score logits")
            exposed_score = None
            if expose_geometry:
                if memory_already_encoded:
                    exposed_score = object_score_logits.clone()
                else:
                    exposed_score = _store_inference_tensor(
                        object_score_logits, inference_state["storage_device"]
                    )
                    if exposed_score is object_score_logits:
                        exposed_score = exposed_score.clone()
            prediction = VideoFramePrediction(
                frame_idx=frame_idx,
                object_ids=object_ids,
                mask_logits=video_res_masks,
                _commit_token=token,
                memory_mask_logits=(
                    pred_masks_high_res.clone()
                    if expose_geometry and pred_masks_high_res is not None
                    else None
                ),
                object_score_logits=exposed_score,
            )
            try:
                yield prediction
            except GeneratorExit:
                if inference_state.get("pending_frame_commit") is pending:
                    inference_state["pending_frame_commit"] = None
                raise
            if inference_state.get("pending_frame_commit") is pending:
                inference_state["pending_frame_commit"] = None
                raise RuntimeError(
                    f"frame {frame_idx} was not committed before requesting the next frame"
                )

    @torch.inference_mode()
    def reprompt_pending_frame(
        self,
        inference_state,
        prediction: VideoFramePrediction,
        *,
        obj_id: int,
        points,
        labels,
        normalize_coords: bool = True,
        use_prev_mask_logits: bool = False,
    ) -> VideoFramePrediction:
        """Re-decode the pending frame with sparse points without mutating video state.

        Uses the current frame's cached visual features and only the memories of
        frames before ``prediction.frame_idx`` in tracking order (later frames
        when tracking in reverse). Conditioning frames after it are excluded
        even though ordinary tracking attends to them, so a state without a
        conditioning frame before the pending frame is rejected.
        Does not touch ``cond_frame_outputs``, ``point_inputs_per_obj``,
        ``consolidated_frame_inds``, or ``forward_history_retention``. The returned
        candidate can be passed to :meth:`commit_video_frame`, or discarded by
        committing the original ``prediction`` instead. Accepting the candidate
        applies the model's point-prompt memory policy only to ``obj_id``.
        The frame remains a non-conditioning frame.
        """
        pending = inference_state.get("pending_frame_commit")
        if not isinstance(pending, _PendingVideoFrameCommit):
            raise RuntimeError("no video frame is awaiting commit")
        if pending.token is not prediction._commit_token:
            raise ValueError("prediction does not match the pending video frame")
        if pending.frame_idx != prediction.frame_idx:
            raise ValueError("prediction frame index does not match the pending frame")
        if pending.object_ids != prediction.object_ids:
            raise ValueError("prediction object IDs do not match the pending frame")
        if pending.storage_key != "non_cond_frame_outputs" or pending.memory_already_encoded:
            raise ValueError("re-prompting is only supported for unencoded non-conditioning frames")
        if obj_id not in pending.object_ids:
            raise ValueError(f"object {obj_id} is not present in the pending frame")

        obj_idx = inference_state["obj_id_to_idx"][obj_id]
        pts = (
            points.detach().to(dtype=torch.float32)
            if isinstance(points, torch.Tensor)
            else torch.as_tensor(points, dtype=torch.float32)
        )
        lbls = (
            labels.detach().to(dtype=torch.int32)
            if isinstance(labels, torch.Tensor)
            else torch.as_tensor(labels, dtype=torch.int32)
        )
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
            raise ValueError("re-prompt points must have nonempty shape [P, 2]")
        if lbls.ndim != 1 or lbls.shape[0] != pts.shape[0]:
            raise ValueError("re-prompt labels must have shape [P] matching points")
        if not bool(torch.isfinite(pts).all()):
            raise ValueError("re-prompt points must be finite")
        if not bool(((lbls == 0) | (lbls == 1)).all()):
            raise ValueError("re-prompt labels must be binary 0 (negative) or 1 (positive)")

        if normalize_coords:
            video_H = inference_state["video_height"]
            video_W = inference_state["video_width"]
            pts = pts / torch.tensor([video_W, video_H], dtype=torch.float32, device=pts.device)
        pts = (pts * self.image_size).to(inference_state["device"]).unsqueeze(0)
        lbls = lbls.to(inference_state["device"]).unsqueeze(0)
        point_inputs = {"point_coords": pts, "point_labels": lbls}

        prev_sam_mask_logits = None
        if use_prev_mask_logits:
            stored_masks = pending.current_out.get("pred_masks")
            if isinstance(stored_masks, torch.Tensor):
                prev_sam_mask_logits = torch.clamp(
                    stored_masks[obj_idx : obj_idx + 1].to(
                        inference_state["device"], non_blocking=True
                    ),
                    -32.0,
                    32.0,
                )

        batch_size = len(pending.object_ids)
        memory = _memory_before(
            inference_state["output_dict"]
            if batch_size == 1
            else inference_state["output_dict_per_obj"][obj_idx],
            pending.frame_idx,
            pending.reverse,
        )
        if not memory["cond_frame_outputs"]:
            raise ValueError("re-prompting needs a conditioning frame before the pending frame")
        if batch_size == 1:
            new_out, pred_masks_gpu = self._run_single_frame_inference(
                inference_state=inference_state,
                output_dict=memory,
                frame_idx=pending.frame_idx,
                batch_size=1,
                is_init_cond_frame=False,
                point_inputs=point_inputs,
                mask_inputs=None,
                reverse=pending.reverse,
                run_mem_encoder=False,
                prev_sam_mask_logits=prev_sam_mask_logits,
                prefetch_frame_idx=None,
                retain_high_res_masks=True,
            )
            new_high_res = new_out.pop("pred_masks_high_res")
            if not isinstance(new_high_res, torch.Tensor):
                raise TypeError("re-prompted frame is missing high-resolution logits")
        else:
            obj_out, obj_pred_masks_gpu = self._run_single_frame_inference(
                inference_state=inference_state,
                output_dict=memory,
                frame_idx=pending.frame_idx,
                batch_size=1,
                is_init_cond_frame=False,
                point_inputs=point_inputs,
                mask_inputs=None,
                reverse=pending.reverse,
                run_mem_encoder=False,
                prev_sam_mask_logits=prev_sam_mask_logits,
                prefetch_frame_idx=None,
                retain_high_res_masks=True,
            )
            obj_high_res = obj_out.pop("pred_masks_high_res")
            if not isinstance(obj_high_res, torch.Tensor) or pending.pred_masks_high_res is None:
                raise TypeError("re-prompted frame is missing high-resolution logits")
            new_out = pending.current_out.copy()
            for key in ("pred_masks", "obj_ptr", "object_score_logits"):
                base_tensor = new_out[key]
                updated_slice = obj_out[key]
                if not isinstance(base_tensor, torch.Tensor) or not isinstance(updated_slice, torch.Tensor):
                    raise TypeError(f"pending frame has invalid {key} tensor")
                merged = base_tensor.clone()
                merged[obj_idx : obj_idx + 1] = updated_slice
                new_out[key] = merged
            new_high_res = pending.pred_masks_high_res.clone()
            new_high_res[obj_idx : obj_idx + 1] = obj_high_res
            pred_masks_tensor = new_out["pred_masks"]
            assert isinstance(pred_masks_tensor, torch.Tensor)
            pred_masks_gpu = pred_masks_tensor.to(inference_state["device"], non_blocking=True)
            pred_masks_gpu[obj_idx : obj_idx + 1] = obj_pred_masks_gpu

        _, video_res_masks = self._get_orig_video_res_output(
            inference_state, pred_masks_gpu
        )
        object_score_logits = new_out["object_score_logits"]
        if not isinstance(object_score_logits, torch.Tensor):
            raise TypeError("re-prompted frame has invalid object-score logits")
        alt_token = object()
        alt_pending = _PendingVideoFrameCommit(
            token=alt_token,
            frame_idx=pending.frame_idx,
            object_ids=pending.object_ids,
            storage_key=pending.storage_key,
            current_out=new_out,
            pred_masks_high_res=new_high_res,
            memory_already_encoded=False,
            reverse=pending.reverse,
            reprompted_obj_idx=obj_idx,
        )
        pending.alternates[alt_token] = alt_pending
        return VideoFramePrediction(
            frame_idx=pending.frame_idx,
            object_ids=pending.object_ids,
            mask_logits=video_res_masks,
            _commit_token=alt_token,
            memory_mask_logits=new_high_res.clone(),
            object_score_logits=object_score_logits.clone(),
        )

    @torch.inference_mode()
    def commit_video_frame(
        self,
        inference_state,
        prediction: VideoFramePrediction,
        *,
        adjusted_mask_logits: torch.Tensor | None = None,
        geometry_mask_delta: torch.Tensor | None = None,
        write_memory: bool = True,
    ) -> CommittedVideoFrame:
        """Commit a predicted or replacement mask to the recurrent video state.

        Replacement logits must have the same ``[objects, 1, H, W]`` shape as
        ``prediction.mask_logits``. Boolean masks are accepted and converted to
        high-confidence foreground/background logits before memory encoding.

        ``geometry_mask_delta`` instead adds floating-point evidence on the
        native ``prediction.memory_mask_logits`` grid. It preserves prediction
        encoding semantics, including the model's object score and pointer.
        The delta is resized and added to the existing low/video-resolution
        logits, so a zero delta preserves all three original representations.
        Geometry is unavailable for already encoded prompt frames. The two
        adjustment mechanisms are mutually exclusive.
        """
        pending = inference_state.get("pending_frame_commit")
        if not isinstance(pending, _PendingVideoFrameCommit):
            raise RuntimeError("no video frame is awaiting commit")
        if pending.token is prediction._commit_token:
            active = pending
        elif prediction._commit_token in pending.alternates:
            active = pending.alternates[prediction._commit_token]
        else:
            raise ValueError("prediction does not match the pending video frame")
        if active.frame_idx != prediction.frame_idx:
            raise ValueError("prediction frame index does not match the pending frame")
        if active.object_ids != prediction.object_ids:
            raise ValueError("prediction object IDs do not match the pending frame")
        retention = self._forward_retention(inference_state)
        if retention is not None:
            if retention.policy != self._forward_policy(retention.policy.max_objects):
                raise RuntimeError("memory selector settings changed after retention was configured")
            retention.require_next(active.frame_idx, active.reverse)
        if adjusted_mask_logits is not None and geometry_mask_delta is not None:
            raise ValueError("legacy replacement and geometry delta are mutually exclusive")
        if not write_memory:
            if adjusted_mask_logits is not None or geometry_mask_delta is not None:
                raise ValueError("write_memory=False cannot be combined with mask adjustments")
            if active.storage_key != "non_cond_frame_outputs" or active.memory_already_encoded:
                raise ValueError("write_memory=False is only supported for non-conditioning tracking frames")
            inference_state["select_available_non_cond_memories"] = True
            # Re-tracking can leave memory from an earlier pass on this frame.
            # The caller rejected the frame, so later frames must not read it.
            inference_state["output_dict"]["non_cond_frame_outputs"].pop(active.frame_idx, None)
            for obj_output_dict in inference_state["output_dict_per_obj"].values():
                obj_output_dict["non_cond_frame_outputs"].pop(active.frame_idx, None)
            inference_state["frames_already_tracked"][active.frame_idx] = {
                "reverse": active.reverse
            }
            self._retain_forward_history(inference_state, active.frame_idx)
            inference_state["pending_frame_commit"] = None
            return CommittedVideoFrame(
                frame_idx=active.frame_idx,
                object_ids=active.object_ids,
                mask_logits=prediction.mask_logits,
            )

        # Prepare a separate output before encoding. Invalid adjustments or an
        # encoder failure must not mutate the pending prediction's stored masks.
        current_out = active.current_out.copy()
        device = inference_state["device"]
        output_mask_logits = prediction.mask_logits
        high_res_masks = active.pred_masks_high_res
        mask_was_adjusted = adjusted_mask_logits is not None
        if adjusted_mask_logits is not None:
            if adjusted_mask_logits.shape != prediction.mask_logits.shape:
                raise ValueError(
                    "adjusted mask logits must match prediction shape "
                    f"{tuple(prediction.mask_logits.shape)}, received "
                    f"{tuple(adjusted_mask_logits.shape)}"
                )
            if adjusted_mask_logits.dtype == torch.bool:
                adjusted_mask_logits = torch.where(
                    adjusted_mask_logits,
                    torch.tensor(32.0, device=adjusted_mask_logits.device),
                    torch.tensor(-32.0, device=adjusted_mask_logits.device),
                )
            elif not adjusted_mask_logits.is_floating_point():
                raise TypeError("adjusted mask logits must be floating point or boolean")
            if not bool(torch.isfinite(adjusted_mask_logits).all()):
                raise ValueError("adjusted mask logits must be finite")
            adjusted_mask_logits = adjusted_mask_logits.detach().to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            if not bool(torch.isfinite(adjusted_mask_logits).all()):
                raise ValueError("adjusted mask logits overflowed the memory dtype")
            stored_mask_logits = current_out["pred_masks"]
            if not isinstance(stored_mask_logits, torch.Tensor):
                raise RuntimeError("The pending frame output has no tensor mask logits")
            low_res_masks = torch.nn.functional.interpolate(
                adjusted_mask_logits,
                size=stored_mask_logits.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            high_res_masks = torch.nn.functional.interpolate(
                adjusted_mask_logits,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
            if not bool(torch.isfinite(low_res_masks).all()) or not bool(torch.isfinite(high_res_masks).all()):
                raise ValueError("adjusted mask resampling produced nonfinite logits")
            current_out["pred_masks"] = _store_inference_tensor(
                low_res_masks, inference_state["storage_device"])
            output_mask_logits = adjusted_mask_logits

        if geometry_mask_delta is not None:
            if high_res_masks is None or active.memory_already_encoded:
                raise ValueError("geometry requires an unencoded prediction with native logits")
            if geometry_mask_delta.shape != high_res_masks.shape:
                raise ValueError(
                    "geometry delta must match native memory shape "
                    f"{tuple(high_res_masks.shape)}, received {tuple(geometry_mask_delta.shape)}"
                )
            if not geometry_mask_delta.is_floating_point():
                raise TypeError("geometry delta must be floating point logits")
            if not bool(torch.isfinite(geometry_mask_delta).all()):
                raise ValueError("geometry delta must be finite")
            delta = geometry_mask_delta.detach().to(device=device, dtype=high_res_masks.dtype)
            high_res_masks = high_res_masks + delta
            stored_mask_logits = current_out["pred_masks"]
            if not isinstance(stored_mask_logits, torch.Tensor):
                raise RuntimeError("The pending frame output has no tensor mask logits")
            corrected_low_res_masks = add_geometry_delta(stored_mask_logits, delta)
            current_out["pred_masks"] = corrected_low_res_masks
            output_mask_logits = add_geometry_delta(prediction.mask_logits, delta)
            if not all(bool(torch.isfinite(value).all()) for value in (
                high_res_masks, corrected_low_res_masks, output_mask_logits
            )):
                raise ValueError("geometry correction produced nonfinite logits")

        if not active.memory_already_encoded or mask_was_adjusted:
            if high_res_masks is None:
                raise RuntimeError("pending frame has no mask available for memory encoding")
            object_score_logits = current_out["object_score_logits"]
            if not isinstance(object_score_logits, torch.Tensor):
                raise TypeError("pending frame has invalid object-score logits")
            profiler = inference_state.get("gpu_stage_profiler")
            profile_context = (
                profiler.frame(active.frame_idx, "memory")
                if isinstance(profiler, GpuStageProfiler)
                else contextlib.nullcontext()
            )
            with profile_context:
                maskmem_features, maskmem_pos_enc = self._run_memory_encoder(
                    inference_state=inference_state,
                    frame_idx=active.frame_idx,
                    batch_size=len(active.object_ids),
                    high_res_masks=high_res_masks,
                    object_score_logits=object_score_logits.to(
                        device, non_blocking=True
                    ),
                    is_mask_from_pts=(
                        mask_was_adjusted
                        or active.storage_key == "cond_frame_outputs"
                    ),
                    reprompted_obj_idx=active.reprompted_obj_idx,
                )
            current_out["maskmem_features"] = maskmem_features
            current_out["maskmem_pos_enc"] = maskmem_pos_enc
            if not active.memory_already_encoded:
                # The prediction keeps its score on the compute device until
                # memory encoding consumes it. Apply the storage policy on commit.
                current_out["object_score_logits"] = _store_inference_tensor(
                    object_score_logits, inference_state["storage_device"]
                )

        output_dict = inference_state["output_dict"]
        output_dict[active.storage_key][active.frame_idx] = current_out
        self._add_output_per_object(
            inference_state,
            active.frame_idx,
            current_out,
            active.storage_key,
        )
        inference_state["frames_already_tracked"][active.frame_idx] = {
            "reverse": active.reverse
        }
        self._retain_forward_history(inference_state, active.frame_idx)
        inference_state["pending_frame_commit"] = None
        return CommittedVideoFrame(
            frame_idx=active.frame_idx,
            object_ids=active.object_ids,
            mask_logits=output_mask_logits,
        )

    def _add_output_per_object(
        self, inference_state, frame_idx, current_out, storage_key
    ):
        """
        Split a multi-object output into per-object output slices and add them into
        `output_dict_per_obj`. The resulting slices share the same tensor storage.
        """
        maskmem_features = current_out["maskmem_features"]
        assert maskmem_features is None or isinstance(maskmem_features, torch.Tensor)

        maskmem_pos_enc = current_out["maskmem_pos_enc"]
        assert maskmem_pos_enc is None or isinstance(maskmem_pos_enc, list)

        output_dict_per_obj = inference_state["output_dict_per_obj"]
        for obj_idx, obj_output_dict in output_dict_per_obj.items():
            obj_slice = slice(obj_idx, obj_idx + 1)
            obj_out = {
                "maskmem_features": None,
                "maskmem_pos_enc": None,
                "pred_masks": current_out["pred_masks"][obj_slice],
                "obj_ptr": current_out["obj_ptr"][obj_slice],
                "object_score_logits": current_out["object_score_logits"][obj_slice],
            }
            if maskmem_features is not None:
                obj_out["maskmem_features"] = maskmem_features[obj_slice]
            if maskmem_pos_enc is not None:
                obj_out["maskmem_pos_enc"] = [x[obj_slice] for x in maskmem_pos_enc]
            obj_output_dict[storage_key][frame_idx] = obj_out

    @torch.inference_mode()
    def clear_all_prompts_in_frame(
        self, inference_state, frame_idx, obj_id, need_output=True
    ):
        """Remove all input points or mask in a specific frame for a given object."""
        self._validate_forward_prompt(inference_state, frame_idx, obj_id)
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)

        # Clear the conditioning information on the given frame
        inference_state["point_inputs_per_obj"][obj_idx].pop(frame_idx, None)
        inference_state["mask_inputs_per_obj"][obj_idx].pop(frame_idx, None)

        temp_output_dict_per_obj = inference_state["temp_output_dict_per_obj"]
        temp_output_dict_per_obj[obj_idx]["cond_frame_outputs"].pop(frame_idx, None)
        temp_output_dict_per_obj[obj_idx]["non_cond_frame_outputs"].pop(frame_idx, None)

        # Check and see if there are still any inputs left on this frame
        batch_size = self._get_obj_num(inference_state)
        frame_has_input = False
        for obj_idx2 in range(batch_size):
            if frame_idx in inference_state["point_inputs_per_obj"][obj_idx2]:
                frame_has_input = True
                break
            if frame_idx in inference_state["mask_inputs_per_obj"][obj_idx2]:
                frame_has_input = True
                break

        # If this frame has no remaining inputs for any objects, we further clear its
        # conditioning frame status
        if not frame_has_input:
            output_dict = inference_state["output_dict"]
            consolidated_frame_inds = inference_state["consolidated_frame_inds"]
            consolidated_frame_inds["cond_frame_outputs"].discard(frame_idx)
            consolidated_frame_inds["non_cond_frame_outputs"].discard(frame_idx)
            # Remove the frame's conditioning output (possibly downgrading it to non-conditioning)
            out = output_dict["cond_frame_outputs"].pop(frame_idx, None)
            if out is not None:
                # The frame is not a conditioning frame anymore since it's not receiving inputs,
                # so we "downgrade" its output (if exists) to a non-conditioning frame output.
                output_dict["non_cond_frame_outputs"][frame_idx] = out
                inference_state["frames_already_tracked"].pop(frame_idx, None)
            # Similarly, do it for the sliced output on each object.
            for obj_idx2 in range(batch_size):
                obj_output_dict = inference_state["output_dict_per_obj"][obj_idx2]
                obj_out = obj_output_dict["cond_frame_outputs"].pop(frame_idx, None)
                if obj_out is not None:
                    obj_output_dict["non_cond_frame_outputs"][frame_idx] = obj_out

            # If all the conditioning frames have been removed, we also clear the tracking outputs
            if len(output_dict["cond_frame_outputs"]) == 0:
                self._reset_tracking_results(inference_state)

        if not need_output:
            return
        # Finally, output updated masks per object (after removing the inputs above)
        obj_ids = inference_state["obj_ids"]
        is_cond = any(
            frame_idx in obj_temp_output_dict["cond_frame_outputs"]
            for obj_temp_output_dict in temp_output_dict_per_obj.values()
        )
        consolidated_out = self._consolidate_temp_output_across_obj(
            inference_state,
            frame_idx,
            is_cond=is_cond,
            run_mem_encoder=False,
            consolidate_at_video_res=True,
        )
        _, video_res_masks = self._get_orig_video_res_output(
            inference_state, consolidated_out["pred_masks_video_res"]
        )
        return frame_idx, obj_ids, video_res_masks

    @torch.inference_mode()
    def reset_state(self, inference_state):
        """Remove all input points or mask in all frames throughout the video."""
        self._reset_tracking_results(inference_state)
        # Remove all object ids
        inference_state["obj_id_to_idx"].clear()
        inference_state["obj_idx_to_id"].clear()
        inference_state["obj_ids"].clear()
        inference_state["point_inputs_per_obj"].clear()
        inference_state["mask_inputs_per_obj"].clear()
        inference_state["output_dict_per_obj"].clear()
        inference_state["temp_output_dict_per_obj"].clear()

    def _reset_tracking_results(self, inference_state):
        """Reset all tracking inputs and results across the videos."""
        retention = self._forward_retention(inference_state)
        if retention is not None:
            retention.reset()
            inference_state["pending_frame_commit"] = None
        for v in inference_state["point_inputs_per_obj"].values():
            v.clear()
        for v in inference_state["mask_inputs_per_obj"].values():
            v.clear()
        for v in inference_state["output_dict_per_obj"].values():
            v["cond_frame_outputs"].clear()
            v["non_cond_frame_outputs"].clear()
        for v in inference_state["temp_output_dict_per_obj"].values():
            v["cond_frame_outputs"].clear()
            v["non_cond_frame_outputs"].clear()
        inference_state["output_dict"]["cond_frame_outputs"].clear()
        inference_state["output_dict"]["non_cond_frame_outputs"].clear()
        inference_state["consolidated_frame_inds"]["cond_frame_outputs"].clear()
        inference_state["consolidated_frame_inds"]["non_cond_frame_outputs"].clear()
        inference_state["tracking_has_started"] = False
        inference_state["frames_already_tracked"].clear()
        inference_state["select_available_non_cond_memories"] = False

    def _get_image_feature(
        self, inference_state, frame_idx, batch_size, *, preserve_compiled_outputs: bool = False
    ):
        """Compute the image features on a given frame."""
        # Look up in the cache first
        cached_features = inference_state["cached_features"]
        image, backbone_out = cached_features.get(frame_idx, (None, None))
        if backbone_out is None:
            # Cache miss -- we will run inference on a single image
            device = inference_state["device"]
            active_frame_lease = inference_state.get("active_frame_lease")
            if isinstance(active_frame_lease, GpuFrameLease):
                active_frame_lease.release()
                inference_state["active_frame_lease"] = None

            feature_pipeline = inference_state.get("feature_pipeline")
            if isinstance(feature_pipeline, GpuImageFeaturePipeline):
                encoded_feature = feature_pipeline.acquire(frame_idx)
            else:
                profiler = inference_state.get("gpu_stage_profiler")
                profile_context = (
                    profiler.frame(frame_idx, "demand")
                    if isinstance(profiler, GpuStageProfiler)
                    else contextlib.nullcontext()
                )
                with profile_context:
                    encoded_feature = self._encode_image_feature(
                        inference_state, frame_idx, preserve_compiled_outputs=preserve_compiled_outputs
                    )
            image = encoded_feature.image
            backbone_out = encoded_feature.backbone_out
            inference_state["active_frame_lease"] = encoded_feature.frame_lease
            # Cache the most recent frame's feature (for repeated interactions with
            # a frame; we can use an LRU cache for more frames in the future).
            inference_state["cached_features"] = {frame_idx: (image, backbone_out)}
            inference_state["_prepared_features_cache"] = None
        else:
            prepared_cache = inference_state.get("_prepared_features_cache")
            if (
                prepared_cache is not None
                and prepared_cache[0] == frame_idx
                and prepared_cache[1] == batch_size
                and prepared_cache[2] is backbone_out
            ):
                return prepared_cache[3]

        # expand the features to have the same dimension as the number of objects
        if image.size(0) == batch_size:
            expanded_image = image
            expanded_backbone_out = backbone_out
        else:
            expanded_image = image.expand(batch_size, -1, -1, -1)
            expanded_backbone_out = {
                "backbone_fpn": [
                    feat.expand(batch_size, -1, -1, -1)
                    for feat in backbone_out["backbone_fpn"]
                ],
                "vision_pos_enc": [
                    pos.expand(batch_size, -1, -1, -1)
                    for pos in backbone_out["vision_pos_enc"]
                ],
            }

        features = self._prepare_backbone_features(expanded_backbone_out)
        features = (expanded_image,) + features
        inference_state["_prepared_features_cache"] = (
            frame_idx,
            batch_size,
            backbone_out,
            features,
        )
        return features

    def _encode_image_feature(
        self,
        inference_state,
        frame_idx: int,
        *,
        preserve_compiled_outputs: bool = False,
    ) -> EncodedImageFeature:
        frame_lease: GpuFrameLease | None = None
        try:
            frame_stager = inference_state.get("frame_stager")
            if isinstance(frame_stager, GpuFrameStager):
                frame_lease = frame_stager.acquire(frame_idx)
                frame_stager.prefetch_adjacent(frame_idx)
                image = frame_lease.tensor.float().unsqueeze(0)
            elif isinstance(inference_state["images"], RgbFrameSource):
                image = inference_state["images"].frame_on_device(
                    frame_idx, inference_state["device"]
                ).unsqueeze(0)
            else:
                image = (
                    inference_state["images"][frame_idx]
                    .to(inference_state["device"])
                    .float()
                    .unsqueeze(0)
                )
            backbone_out = self.forward_image(image)
            if preserve_compiled_outputs:
                # Concurrent prefetch and frozen previews can outlive the next
                # encoder call, which may overwrite compiled CUDA graph buffers.
                backbone_out = {
                    "backbone_fpn": [
                        tensor.clone() for tensor in backbone_out["backbone_fpn"]
                    ],
                    "vision_pos_enc": [
                        tensor.clone() for tensor in backbone_out["vision_pos_enc"]
                    ],
                }
            return EncodedImageFeature(
                frame_idx=frame_idx,
                image=image,
                backbone_out=backbone_out,
                frame_lease=frame_lease,
            )
        except BaseException:
            if frame_lease is not None:
                frame_lease.release()
            raise

    def _run_single_frame_inference(
        self,
        inference_state,
        output_dict,
        frame_idx,
        batch_size,
        is_init_cond_frame,
        point_inputs,
        mask_inputs,
        reverse,
        run_mem_encoder,
        prev_sam_mask_logits=None,
        prefetch_frame_idx: int | None = None,
        retain_high_res_masks: bool = False,
    ):
        """Run tracking on a single frame based on current inputs and previous memory."""
        profiler = inference_state.get("gpu_stage_profiler")
        profile_role = "prompt" if point_inputs is not None or mask_inputs is not None else "tracking"
        profile_context = (
            profiler.frame(frame_idx, profile_role)
            if isinstance(profiler, GpuStageProfiler)
            else contextlib.nullcontext()
        )
        with profile_context:
            # Retrieve correct image features before launching the independent next
            # frame encoder, then enqueue recurrent tracking work on this stream.
            (
                _,
                _,
                current_vision_feats,
                current_vision_pos_embeds,
                feat_sizes,
            ) = self._get_image_feature(inference_state, frame_idx, batch_size)
            feature_pipeline = inference_state.get("feature_pipeline")
            if isinstance(feature_pipeline, GpuImageFeaturePipeline):
                warmup_frames_remaining = inference_state[
                    "concurrent_encoder_warmup_frames_remaining"
                ]
                if profile_role == "tracking" and warmup_frames_remaining > 0:
                    inference_state[
                        "concurrent_encoder_warmup_frames_remaining"
                    ] = warmup_frames_remaining - 1
                elif prefetch_frame_idx is not None:
                    feature_pipeline.prefetch(prefetch_frame_idx)

            # point and mask should not appear as input simultaneously on the same frame
            assert point_inputs is None or mask_inputs is None
            current_out = self.track_step(
                frame_idx=frame_idx,
                is_init_cond_frame=is_init_cond_frame,
                current_vision_feats=current_vision_feats,
                current_vision_pos_embeds=current_vision_pos_embeds,
                feat_sizes=feat_sizes,
                point_inputs=point_inputs,
                mask_inputs=mask_inputs,
                output_dict=output_dict,
                num_frames=inference_state["num_frames"],
                track_in_reverse=reverse,
                run_mem_encoder=run_mem_encoder,
                prev_sam_mask_logits=prev_sam_mask_logits,
                select_available_non_cond_memories=bool(
                    inference_state.get("select_available_non_cond_memories", False)
                ),
            )

        # optionally offload the output to CPU memory to save GPU space
        storage_device = inference_state["storage_device"]
        maskmem_features = current_out["maskmem_features"]
        if maskmem_features is not None:
            maskmem_features = maskmem_features.to(torch.bfloat16)
            maskmem_features = _store_inference_tensor(maskmem_features, storage_device)
        pred_masks_gpu = current_out["pred_masks"]
        # potentially fill holes in the predicted masks
        if self.fill_hole_area > 0:
            pred_masks_gpu = fill_holes_in_mask_scores(
                pred_masks_gpu, self.fill_hole_area
            )
        pred_masks = _store_inference_tensor(pred_masks_gpu, storage_device)
        # "maskmem_pos_enc" is the same across frames, so we only need to store one copy of it
        maskmem_pos_enc = self._get_maskmem_pos_enc(inference_state, current_out)
        # Object pointers are small individually but one is retained per frame. Store
        # them with the rest of the inference state so long videos do not grow VRAM;
        # memory attention moves only its bounded selected pointer window to CUDA.
        obj_ptr = _store_inference_tensor(current_out["obj_ptr"], storage_device)
        object_score_logits = current_out["object_score_logits"]
        if not retain_high_res_masks:
            object_score_logits = _store_inference_tensor(object_score_logits, storage_device)
        # make a compact version of this frame's output to reduce the state size
        compact_current_out = {
            "maskmem_features": maskmem_features,
            "maskmem_pos_enc": maskmem_pos_enc,
            "pred_masks": pred_masks,
            "obj_ptr": obj_ptr,
            "object_score_logits": object_score_logits,
        }
        if retain_high_res_masks:
            if run_mem_encoder:
                raise ValueError(
                    "high-resolution logits are retained only for deferred memory commit"
                )
            compact_current_out["pred_masks_high_res"] = current_out[
                "pred_masks_high_res"
            ]
        return compact_current_out, pred_masks_gpu

    def _run_memory_encoder(
        self,
        inference_state,
        frame_idx,
        batch_size,
        high_res_masks,
        object_score_logits,
        is_mask_from_pts,
        reprompted_obj_idx: int | None = None,
    ):
        """
        Run the memory encoder on `high_res_masks`. This is usually after applying
        non-overlapping constraints to object scores. Since their scores changed, their
        memory also need to be computed again with the memory encoder.
        """
        # Retrieve correct image features
        _, _, current_vision_feats, _, feat_sizes = self._get_image_feature(
            inference_state, frame_idx, batch_size
        )
        maskmem_features, maskmem_pos_enc = self._encode_new_memory(
            current_vision_feats=current_vision_feats,
            feat_sizes=feat_sizes,
            pred_masks_high_res=high_res_masks,
            object_score_logits=object_score_logits,
            is_mask_from_pts=is_mask_from_pts,
            reprompted_obj_idx=reprompted_obj_idx,
        )

        # optionally offload the output to CPU memory to save GPU space
        storage_device = inference_state["storage_device"]
        maskmem_features = maskmem_features.to(torch.bfloat16)
        maskmem_features = _store_inference_tensor(maskmem_features, storage_device)
        # "maskmem_pos_enc" is the same across frames, so we only need to store one copy of it
        maskmem_pos_enc = self._get_maskmem_pos_enc(
            inference_state, {"maskmem_pos_enc": maskmem_pos_enc}
        )
        return maskmem_features, maskmem_pos_enc

    def _get_maskmem_pos_enc(self, inference_state, current_out):
        """
        `maskmem_pos_enc` is the same across frames and objects, so we cache it as
        a constant in the inference session to reduce session storage size.
        """
        model_constants = inference_state["constants"]
        # "out_maskmem_pos_enc" should be either a list of tensors or None
        out_maskmem_pos_enc = current_out["maskmem_pos_enc"]
        if out_maskmem_pos_enc is not None:
            if "maskmem_pos_enc" not in model_constants:
                assert isinstance(out_maskmem_pos_enc, list)
                # only take the slice for one object, since it's same across objects
                maskmem_pos_enc = [x[0:1].clone() for x in out_maskmem_pos_enc]
                model_constants["maskmem_pos_enc"] = maskmem_pos_enc
            else:
                maskmem_pos_enc = model_constants["maskmem_pos_enc"]
            # expand the cached maskmem_pos_enc to the actual batch size
            batch_size = out_maskmem_pos_enc[0].size(0)
            if (
                out_maskmem_pos_enc[0].ndim == 3
            ):  # (B, HW, C) because of spatial perceiver
                expanded_maskmem_pos_enc = [
                    x.expand(batch_size, -1, -1) for x in maskmem_pos_enc
                ]
            else:  # (B, C, H, W)
                expanded_maskmem_pos_enc = [
                    x.expand(batch_size, -1, -1, -1) for x in maskmem_pos_enc
                ]
        else:
            expanded_maskmem_pos_enc = None
        return expanded_maskmem_pos_enc

    @torch.inference_mode()
    def remove_object(self, inference_state, obj_id, strict=False, need_output=True):
        """
        Remove an object id from the tracking state. If strict is True, we check whether
        the object id actually exists and raise an error if it doesn't exist.
        """
        self._validate_forward_prompt(inference_state, 0, obj_id)
        old_obj_idx_to_rm = inference_state["obj_id_to_idx"].get(obj_id, None)
        updated_frames = []
        # Check whether this object_id to remove actually exists and possibly raise an error.
        if old_obj_idx_to_rm is None:
            if not strict:
                return inference_state["obj_ids"], updated_frames
            raise RuntimeError(
                f"Cannot remove object id {obj_id} as it doesn't exist. "
                f"All existing object ids: {inference_state['obj_ids']}."
            )

        # If this is the only remaining object id, we simply reset the state.
        if len(inference_state["obj_id_to_idx"]) == 1:
            self.reset_state(inference_state)
            return inference_state["obj_ids"], updated_frames

        # There are still remaining objects after removing this object id. In this case,
        # we need to delete the object storage from inference state tensors.
        # Step 0: clear the input on those frames where this object id has point or mask input
        # (note that this step is required as it might downgrade conditioning frames to
        # non-conditioning ones)
        obj_input_frames_inds = set()
        obj_input_frames_inds.update(
            inference_state["point_inputs_per_obj"][old_obj_idx_to_rm]
        )
        obj_input_frames_inds.update(
            inference_state["mask_inputs_per_obj"][old_obj_idx_to_rm]
        )
        for frame_idx in obj_input_frames_inds:
            self.clear_all_prompts_in_frame(
                inference_state, frame_idx, obj_id, need_output=False
            )

        # Step 1: Update the object id mapping (note that it must be done after Step 0,
        # since Step 0 still requires the old object id mappings in inference_state)
        old_obj_ids = inference_state["obj_ids"]
        old_obj_inds = list(range(len(old_obj_ids)))
        remain_old_obj_inds = old_obj_inds.copy()
        remain_old_obj_inds.remove(old_obj_idx_to_rm)
        new_obj_ids = [old_obj_ids[old_idx] for old_idx in remain_old_obj_inds]
        new_obj_inds = list(range(len(new_obj_ids)))
        # build new mappings
        old_idx_to_new_idx = dict(zip(remain_old_obj_inds, new_obj_inds))
        inference_state["obj_id_to_idx"] = dict(zip(new_obj_ids, new_obj_inds))
        inference_state["obj_idx_to_id"] = dict(zip(new_obj_inds, new_obj_ids))
        inference_state["obj_ids"] = new_obj_ids

        # Step 2: For per-object tensor storage, we shift their obj_idx in the dict keys.
        # (note that "consolidated_frame_inds" doesn't need to be updated in this step as
        # it's already handled in Step 0)
        def _map_keys(container):
            new_kvs = []
            for k in old_obj_inds:
                v = container.pop(k)
                if k in old_idx_to_new_idx:
                    new_kvs.append((old_idx_to_new_idx[k], v))
            container.update(new_kvs)

        _map_keys(inference_state["point_inputs_per_obj"])
        _map_keys(inference_state["mask_inputs_per_obj"])
        _map_keys(inference_state["output_dict_per_obj"])
        _map_keys(inference_state["temp_output_dict_per_obj"])

        # Step 3: For packed tensor storage, we index the remaining ids and rebuild the per-object slices.
        def _slice_state(output_dict, storage_key):
            for frame_idx, out in output_dict[storage_key].items():
                out["maskmem_features"] = out["maskmem_features"][remain_old_obj_inds]
                out["maskmem_pos_enc"] = [
                    x[remain_old_obj_inds] for x in out["maskmem_pos_enc"]
                ]
                # "maskmem_pos_enc" is the same across frames, so we only need to store one copy of it
                out["maskmem_pos_enc"] = self._get_maskmem_pos_enc(inference_state, out)
                out["pred_masks"] = out["pred_masks"][remain_old_obj_inds]
                out["obj_ptr"] = out["obj_ptr"][remain_old_obj_inds]
                out["object_score_logits"] = out["object_score_logits"][
                    remain_old_obj_inds
                ]
                # also update the per-object slices
                self._add_output_per_object(
                    inference_state, frame_idx, out, storage_key
                )

        _slice_state(inference_state["output_dict"], "cond_frame_outputs")
        _slice_state(inference_state["output_dict"], "non_cond_frame_outputs")

        # Step 4: Further collect the outputs on those frames in `obj_input_frames_inds`, which
        # could show an updated mask for objects previously occluded by the object being removed
        if need_output:
            temp_output_dict_per_obj = inference_state["temp_output_dict_per_obj"]
            for frame_idx in obj_input_frames_inds:
                is_cond = any(
                    frame_idx in obj_temp_output_dict["cond_frame_outputs"]
                    for obj_temp_output_dict in temp_output_dict_per_obj.values()
                )
                consolidated_out = self._consolidate_temp_output_across_obj(
                    inference_state,
                    frame_idx,
                    is_cond=is_cond,
                    run_mem_encoder=False,
                    consolidate_at_video_res=True,
                )
                _, video_res_masks = self._get_orig_video_res_output(
                    inference_state, consolidated_out["pred_masks_video_res"]
                )
                updated_frames.append((frame_idx, video_res_masks))

        return inference_state["obj_ids"], updated_frames

    def _clear_non_cond_mem_around_input(self, inference_state, frame_idx):
        """
        Remove the non-conditioning memory around the input frame. When users provide
        correction clicks, the surrounding frames' non-conditioning memories can still
        contain outdated object appearance information and could confuse the model.

        This method clears those non-conditioning memories surrounding the interacted
        frame to avoid giving the model both old and new information about the object.
        """
        r = self.memory_temporal_stride_for_eval
        frame_idx_begin = frame_idx - r * self.num_maskmem
        frame_idx_end = frame_idx + r * self.num_maskmem
        output_dict = inference_state["output_dict"]
        non_cond_frame_outputs = output_dict["non_cond_frame_outputs"]
        for t in range(frame_idx_begin, frame_idx_end + 1):
            non_cond_frame_outputs.pop(t, None)
            for obj_output_dict in inference_state["output_dict_per_obj"].values():
                obj_output_dict["non_cond_frame_outputs"].pop(t, None)
