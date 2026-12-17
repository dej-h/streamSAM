"""Verify live commits against an independently run finite-video predictor."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch
from weakref import ref

import cv2
import numpy as np
import torch

from sam2.build_sam import build_sam2_video_predictor

if TYPE_CHECKING:
    from sam2.sam2_video_predictor import SAM2VideoPredictor

POINTS = np.array([[480, 270], [540, 265]], dtype=np.float32)
LABELS = np.array([1, 0], dtype=np.int32)
DELTA_SCALE = 4.0


def native_delta(logits: torch.Tensor) -> torch.Tensor:
    return torch.full_like(logits, DELTA_SCALE)


def write_reference(predictor: SAM2VideoPredictor, video: Path, output: Path) -> None:
    reference = {}
    for name in ("plain", "zero", "delta"):
        state = predictor.init_state(
            video_path=str(video), frame_loading="lazy", offload_video_to_cpu=True,
            offload_state_to_cpu=True, enable_gpu_frame_staging=False,
        )
        try:
            predictor.add_new_points_or_box(state, 0, 1, points=POINTS, labels=LABELS)
            predictions = predictor.propagate_in_video_predictions(
                state, max_frame_num_to_track=2,
            )
            try:
                for index, prediction in enumerate(predictions):
                    assert index == prediction.frame_idx and prediction.object_ids == (1,)
                    delta = None
                    if index == 1:
                        assert prediction.memory_mask_logits is not None
                        if name == "delta":
                            delta = native_delta(prediction.memory_mask_logits)
                        elif name == "zero":
                            delta = torch.zeros_like(prediction.memory_mask_logits)
                    if prediction.memory_mask_logits is not None:
                        reference[f"{name}_{index}_native"] = prediction.memory_mask_logits.cpu()
                    if prediction.object_score_logits is not None:
                        score = prediction.object_score_logits
                        reference[f"{name}_{index}_score"] = score.cpu()
                        reference[f"{name}_{index}_score_on_cpu"] = torch.tensor(score.device.type == "cpu")
                    reference[f"{name}_{index}_prediction"] = prediction.mask_logits.cpu()
                    committed = predictor.commit_video_frame(state, prediction, geometry_mask_delta=delta)
                    reference[f"{name}_{index}_commit"] = committed.mask_logits.cpu()
            finally:
                predictions.close()
        finally:
            predictor.close_video_source(state)
    assert not torch.equal(reference["plain_1_commit"], reference["delta_1_commit"])
    assert not torch.equal(reference["plain_2_prediction"], reference["delta_2_prediction"])
    torch.save(reference, output)


def verify_live(predictor: SAM2VideoPredictor, video: Path, reference_path: Path) -> None:
    from sam2.live_frame import CapturedFrame
    from sam2.live_video_session import LivePromptPreview, LiveVideoSession

    capture = cv2.VideoCapture(str(video))
    try:
        frames = []
        for index in range(3):
            ok, bgr = capture.read()
            assert ok
            frames.append(CapturedFrame(bgr, index * 3, time.monotonic(), index / 30))
    finally:
        capture.release()

    reference = torch.load(reference_path, weights_only=True)
    outcomes = {}
    for name in ("plain", "zero", "delta"):
        with LiveVideoSession(predictor, frames[0], enable_gpu_frame_staging=False) as session:
            session.seed_points(POINTS, labels=LABELS)
            for index, frame in enumerate(frames):
                if index == 2:
                    session.submit_frame(frame)
                prediction = session.predict(frame if index == 1 else None)
                assert not torch.is_inference_mode_enabled()
                assert prediction.frame_idx == index and prediction.object_ids == (1,)
                assert prediction.source.decoded_sequence == frame.decoded_sequence
                assert prediction.source.received_at_monotonic == frame.received_at_monotonic
                assert prediction.source.presentation_time_seconds == frame.presentation_time_seconds
                assert torch.equal(prediction.mask_logits.cpu(), reference[f"{name}_{index}_prediction"])
                assert prediction.object_score_logits is not None
                score = prediction.object_score_logits
                assert (score.device.type == "cpu") == bool(reference[f"{name}_{index}_score_on_cpu"])
                assert torch.equal(score.cpu(), reference[f"{name}_{index}_score"])
                if index:
                    assert prediction.memory_mask_logits is not None
                    assert torch.equal(prediction.memory_mask_logits.cpu(), reference[f"{name}_{index}_native"])
                else:
                    assert prediction.memory_mask_logits is None
                if name == "plain" and index == 1:
                    try:
                        session.predict()
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("a second prediction succeeded while a frame was pending")
                    try:
                        session.commit(replace(prediction))
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("a copied prediction could commit")
                delta = None
                if index == 1:
                    native = prediction.memory_mask_logits
                    assert native is not None
                    if name == "delta":
                        delta = native_delta(native)
                    elif name == "zero":
                        delta = torch.zeros_like(native)
                result = session.commit(
                    prediction if index != 2 else None, geometry_mask_delta=delta
                )
                assert result.frame_idx == index and result.object_ids == (1,)
                assert result.source == prediction.source
                assert torch.equal(result.mask_logits.cpu(), reference[f"{name}_{index}_commit"])
                if name == "plain" and index == 1:
                    try:
                        session.commit(prediction)
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("a second commit succeeded")
        outcomes[name] = "exact"

    with LiveVideoSession(predictor, frames[0], enable_gpu_frame_staging=False) as session:
        results = [session.prompt_points(POINTS, labels=LABELS)]
        results.extend(session.track(frame) for frame in frames[1:])
        for index, result in enumerate(results):
            assert result.object_ids == (1,) and result.processed_index == index
            assert result.decoded_sequence == frames[index].decoded_sequence
            assert result.presentation_time_seconds == frames[index].presentation_time_seconds
            assert np.array_equal(result.masks, reference[f"plain_{index}_commit"].squeeze(1).numpy() > 0)

    with LiveVideoSession(predictor, frames[0]) as session:
        session.seed_points(POINTS, labels=LABELS)
        initial = session.predict()
        try:
            session.commit(initial, geometry_mask_delta=torch.zeros(1))
        except ValueError as error:
            assert "unencoded" in str(error)
        else:
            raise AssertionError("geometry was accepted on a conditioning prompt")

    with LiveVideoSession(predictor, frames[0]) as session:
        for points, labels in (
            (POINTS, np.array([1], dtype=np.int32)),
            (POINTS, np.array([1, 2], dtype=np.int32)),
            (POINTS, np.array([1, 0.5])),
            (POINTS[:, :1], LABELS),
            (np.array([[np.inf, 1]], dtype=np.float32), None),
        ):
            try:
                session.seed_points(points, labels=labels)
            except ValueError:
                pass
            else:
                raise AssertionError("an invalid point or label was accepted")
        session.seed_points(POINTS, labels=LABELS)
        first = session.predict()
        session.commit(first)
        try:
            session.predict(frames[0])
        except ValueError:
            pass
        else:
            raise AssertionError("a duplicate source sequence was accepted")
        pending = session.predict(frames[1])
        try:
            session.commit(first)
        except ValueError:
            pass
        else:
            raise AssertionError("a stale candidate could commit")
        try:
            session.commit(pending, geometry_mask_delta=torch.zeros(1))
        except ValueError:
            pass
        else:
            raise AssertionError("a malformed delta was accepted")
        try:
            session.predict()
        except RuntimeError as error:
            assert "closed" in str(error)
        else:
            raise AssertionError("the session continued after a failed commit")

    with patch.object(predictor, "forward_image", wraps=predictor.forward_image) as encode:
        with patch.object(predictor, "_run_memory_encoder", wraps=predictor._run_memory_encoder) as memory:
            with LivePromptPreview(predictor, frames[0]) as preview:
                single = preview.preview_points(POINTS[:1])
                positive = preview.preview_points(POINTS)
                approved = preview.preview_points(POINTS, labels=LABELS)
                assert not np.array_equal(approved, positive)
                assert np.array_equal(single, preview.preview_points(POINTS[:1]))
                assert not preview.preview_points(POINTS[:0]).any()
                assert np.array_equal(approved, preview.preview_points(POINTS, labels=LABELS))
                assert encode.call_count == 1 and memory.call_count == 0
            with LivePromptPreview(predictor, frames[1]) as next_preview:
                next_preview.preview_points(POINTS, labels=LABELS)
                assert encode.call_count == 2 and memory.call_count == 0
    for coords, labels, expected in (
        (POINTS[:1], None, single),
        (POINTS, None, positive),
        (POINTS, LABELS, approved),
    ):
        with LiveVideoSession(predictor, frames[0]) as session:
            started = session.prompt_points(coords, labels=labels)
            assert np.array_equal(expected, started.masks[0])

    with LiveVideoSession(predictor, frames[0]) as session:
        session.prompt_points(POINTS, labels=LABELS)
        delivered_frame = replace(frames[1])
        held_frame = ref(delivered_frame)
        session.predict(delivered_frame)
        del delivered_frame
        assert held_frame() is not None
        session.close()
        assert held_frame() is None
        assert session.retained_output_count == 0
        try:
            session.commit()
        except RuntimeError as error:
            assert "closed" in str(error)
        else:
            raise AssertionError("a closed session published a pending frame")
    print(json.dumps({"native_feedback": outcomes, "preview_image_encodes_per_frame": 1,
                      "preview_memory_encodes": 0, "approved_preview_matches_first_mask": True}))


def verify_compiled_preview(predictor: SAM2VideoPredictor, video: Path) -> None:
    """Vary the point count past Dynamo's static graph limit, then approve."""
    from sam2.live_frame import CapturedFrame
    from sam2.live_video_session import LivePromptPreview, LiveVideoSession

    capture = cv2.VideoCapture(str(video))
    try:
        ok, bgr = capture.read()
        assert ok
    finally:
        capture.release()
    frame = CapturedFrame(bgr, 0, time.monotonic(), 0.0)
    height, width = bgr.shape[:2]
    points = np.random.default_rng(0).uniform(
        (0, 0), (width, height), size=(64, 2)
    ).astype(np.float32)
    labels = (np.arange(len(points)) % 2 == 0).astype(np.int32)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        with LivePromptPreview(predictor, frame) as preview:
            for n in range(1, len(points) + 1):
                mask = preview.preview_points(points[:n], labels=labels[:n])
                assert mask.shape == (height, width)
            assert not preview.preview_points(points[:0]).any()
            assert np.array_equal(mask, preview.preview_points(points, labels=labels))
        with LiveVideoSession(predictor, frame) as session:
            approved = session.prompt_points(points, labels=labels)
            assert np.array_equal(mask, approved.masks[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-reference", type=Path)
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--compiled-preview", action="store_true")
    args = parser.parse_args()
    predictor = build_sam2_video_predictor(
        "edgetam.yaml", str(args.checkpoint), device="cuda", apply_postprocessing=False,
        hydra_overrides_extra=["++model.compile_video_pipeline=true"] if args.compiled_preview else [],
    )
    if args.compiled_preview:
        verify_compiled_preview(predictor, args.video)
    elif args.write_reference:
        write_reference(predictor, args.video, args.write_reference)
    else:
        verify_live(predictor, args.video, args.reference)


if __name__ == "__main__":
    main()
