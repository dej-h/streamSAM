"""Causal memory selection and per-object memory encoding for re-prompts."""

from __future__ import annotations

import unittest
from typing import Any

import torch

from sam2.modeling.perceiver import PerceiverResampler
from sam2.modeling.position_encoding import PositionEmbeddingSine
from sam2.sam2_video_predictor import VideoFramePrediction, _PendingVideoFrameCommit
from test_forward_history import SelectorHarness, output
from test_geometry_commit import CaptureEncoder


class RepromptHarness(SelectorHarness):
    """Real re-prompt and memory selection; image features and SAM heads are stubbed."""

    def __init__(self) -> None:
        super().__init__(n=7, stride=1, pointers=True, pointer_cap=16)
        self.image_size = 8
        self.fill_hole_area = 0
        self.non_overlap_masks = False
        self.non_overlap_masks_for_mem_enc = False
        self.binarize_mask_from_pts_for_mem_enc = True
        self.sigmoid_scale_for_mem_enc = 1.0
        self.sigmoid_bias_for_mem_enc = 0.0
        self.no_obj_embed_spatial = None
        self.spatial_perceiver = None
        self.memory_encoder = CaptureEncoder()

    def _get_image_feature(self, inference_state: Any, frame_idx: int, batch_size: int, **_: Any) -> Any:
        features = torch.zeros(1, batch_size, 4)
        return None, None, [features], [torch.zeros_like(features)], [(1, 1)]

    def track_step(self, *, frame_idx: int, is_init_cond_frame: bool, current_vision_feats: Any,
                   current_vision_pos_embeds: Any, feat_sizes: Any, output_dict: Any, num_frames: int,
                   track_in_reverse: bool, select_available_non_cond_memories: bool, **_: Any) -> dict[str, Any]:
        self._prepare_memory_conditioned_features(
            frame_idx, is_init_cond_frame, current_vision_feats, current_vision_pos_embeds, feat_sizes,
            output_dict, num_frames, track_in_reverse, select_available_non_cond_memories)
        logits = torch.linspace(-1, 1, 64).reshape(1, 1, 8, 8)
        return {"pred_masks": torch.zeros(1, 1, 2, 2), "pred_masks_high_res": logits,
                "obj_ptr": torch.zeros(1, 4), "object_score_logits": torch.ones(1, 1),
                "maskmem_features": None, "maskmem_pos_enc": None}


def outputs(cond: tuple[int, ...], non_cond: range) -> dict[str, Any]:
    return {"cond_frame_outputs": {t: output(t) for t in cond},
            "non_cond_frame_outputs": {t: output(t) for t in non_cond}}


def pending_state(objects: int, frame_idx: int) -> tuple[dict[str, Any], VideoFramePrediction]:
    token = object()
    pending = _PendingVideoFrameCommit(
        token=token, frame_idx=frame_idx, object_ids=tuple(range(7, 7 + objects)),
        storage_key="non_cond_frame_outputs",
        current_out={"pred_masks": torch.zeros(objects, 1, 2, 2), "obj_ptr": torch.zeros(objects, 4),
                     "object_score_logits": torch.ones(objects, 1)},
        pred_masks_high_res=torch.zeros(objects, 1, 8, 8), memory_already_encoded=False, reverse=False,
    )
    # Frames after the pending one hold a later conditioning prompt and an earlier pass.
    state = {"pending_frame_commit": pending, "device": "cpu", "storage_device": "cpu", "constants": {},
             "video_height": 8, "video_width": 8, "num_frames": 200, "frames_already_tracked": {},
             "obj_id_to_idx": {7 + i: i for i in range(objects)},
             "output_dict": outputs((0, 9), range(1, 12)),
             "output_dict_per_obj": {i: outputs((0, 9), range(1, 12)) for i in range(objects)}}
    prediction = VideoFramePrediction(frame_idx=frame_idx, object_ids=pending.object_ids,
                                      mask_logits=torch.zeros(objects, 1, 8, 8), _commit_token=token)
    return state, prediction


class RepromptMemoryTests(unittest.TestCase):
    def test_batched_spatial_memory_matches_separate_objects(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            encoder = PerceiverResampler(
                dim=8, depth=1, dim_head=8, num_latents_2d=4,
                position_encoding=PositionEmbeddingSine(8),
            ).eval()
            features = torch.randn(2, 8, 4, 4)
        batched, _ = encoder.forward_2d(features)
        separate = [encoder.forward_2d(obj)[0] for obj in features.split(1)]
        torch.testing.assert_close(batched, torch.cat(separate))

    def test_only_the_accepted_object_uses_point_prompt_memory(self) -> None:
        cases = ((1, True, True), (2, True, True), (2, False, True), (2, True, False))
        for objects, accept, binarize in cases:
            with self.subTest(objects=objects, accept=accept, binarize=binarize):
                model = RepromptHarness()
                model.binarize_mask_from_pts_for_mem_enc = binarize
                state, raw = pending_state(objects, 5)
                candidate = model.reprompt_pending_frame(
                    state, raw, obj_id=raw.object_ids[-1], points=[[4.0, 4.0]], labels=[1]
                )
                model.commit_video_frame(state, candidate if accept else raw)
                stored = state["output_dict"]["non_cond_frame_outputs"][5]["maskmem_features"]
                expected = torch.full((objects, 1, 8, 8), 0.5)
                if accept:
                    assert candidate.memory_mask_logits is not None
                    logits = candidate.memory_mask_logits[-1]
                    expected[-1] = (logits > 0).float() if binarize else logits.sigmoid()
                torch.testing.assert_close(stored, expected.bfloat16(), rtol=0, atol=0)

    def test_redecode_reads_exactly_the_memory_of_earlier_frames(self) -> None:
        for objects in (1, 2):
            with self.subTest(objects=objects):
                model = RepromptHarness()
                expected = model.selected(5, outputs((0,), range(1, 5)))
                state, prediction = pending_state(objects, 5)
                model.reprompt_pending_frame(state, prediction, obj_id=7, points=[[4.0, 4.0]], labels=[1])
                actual = model.memory_attention.observed
                assert expected is not None and actual is not None
                torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
                torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
                self.assertEqual(actual[2:], expected[2:])

    def test_redecode_without_an_earlier_conditioning_frame_is_rejected(self) -> None:
        model = RepromptHarness()
        state, prediction = pending_state(1, 5)
        del state["output_dict"]["cond_frame_outputs"][0]
        with self.assertRaisesRegex(ValueError, "conditioning frame before"):
            model.reprompt_pending_frame(state, prediction, obj_id=7, points=[[4.0, 4.0]], labels=[1])
        self.assertIsNone(model.memory_attention.observed)
        self.assertEqual(state["pending_frame_commit"].alternates, {})


if __name__ == "__main__":
    unittest.main()
