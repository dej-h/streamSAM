"""Re-decoding a pending frame reads only memories of frames before it."""

from __future__ import annotations

import unittest
from typing import Any

import torch

from sam2.sam2_video_predictor import VideoFramePrediction, _PendingVideoFrameCommit
from test_forward_history import SelectorHarness, output


class RepromptHarness(SelectorHarness):
    """Real re-prompt and memory selection; image features and SAM heads are stubbed."""

    def __init__(self) -> None:
        super().__init__(n=7, stride=1, pointers=True, pointer_cap=16)
        self.image_size = 8
        self.fill_hole_area = 0
        self.non_overlap_masks = False

    def _get_image_feature(self, inference_state: Any, frame_idx: int, batch_size: int, **_: Any) -> Any:
        return None, None, [torch.zeros(1, 1, 4)], [torch.zeros(1, 1, 4)], [(1, 1)]

    def track_step(self, *, frame_idx: int, is_init_cond_frame: bool, current_vision_feats: Any,
                   current_vision_pos_embeds: Any, feat_sizes: Any, output_dict: Any, num_frames: int,
                   track_in_reverse: bool, select_available_non_cond_memories: bool, **_: Any) -> dict[str, Any]:
        self._prepare_memory_conditioned_features(
            frame_idx, is_init_cond_frame, current_vision_feats, current_vision_pos_embeds, feat_sizes,
            output_dict, num_frames, track_in_reverse, select_available_non_cond_memories)
        return {"pred_masks": torch.zeros(1, 1, 2, 2), "pred_masks_high_res": torch.zeros(1, 1, 8, 8),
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
             "video_height": 8, "video_width": 8, "num_frames": 200,
             "obj_id_to_idx": {7 + i: i for i in range(objects)},
             "output_dict": outputs((0, 9), range(1, 12)),
             "output_dict_per_obj": {i: outputs((0, 9), range(1, 12)) for i in range(objects)}}
    prediction = VideoFramePrediction(frame_idx=frame_idx, object_ids=pending.object_ids,
                                      mask_logits=torch.zeros(objects, 1, 8, 8), _commit_token=token)
    return state, prediction


class RepromptMemoryTests(unittest.TestCase):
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
