from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from sam2.utils.gpu_frame_stager import GpuFrameLease, GpuFrameStager
from sam2.utils.video_stream import RgbFrameSource, create_video_frame_source


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check bounded CUDA staging against direct CUDA preprocessing."
    )
    parser.add_argument("--video", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPU frame staging contract checks")

    device = torch.device("cuda")
    reference = create_video_frame_source(
        video_path=str(arguments.video),
        image_size=256,
        offload_video_to_cpu=True,
        loading_mode="lazy",
        buffer_capacity=4,
        compute_device=device,
    )
    assert isinstance(reference, RgbFrameSource)
    lazy_source = create_video_frame_source(
        video_path=str(arguments.video),
        image_size=256,
        offload_video_to_cpu=True,
        loading_mode="lazy",
        buffer_capacity=4,
        compute_device=device,
    )
    stager = GpuFrameStager(
        frame_source=lazy_source,
        device=device,
        slot_count=2,
    )

    frame_count = min(len(lazy_source), 32)
    active_lease: GpuFrameLease | None = None
    try:
        for frame_idx in range(frame_count):
            if active_lease is not None:
                active_lease.release()
            active_lease = stager.acquire(frame_idx)
            stager.prefetch_adjacent(frame_idx)
            # Compare on the same device. CPU interpolation rounds differently.
            rgb = reference.read_rgb(frame_idx).to(device)
            image = rgb.permute(2, 0, 1).contiguous().float()[None]
            resized = torch.nn.functional.interpolate(
                image, (256, 256), mode="bilinear", antialias=True, align_corners=False
            )[0]
            expected = (resized / 255.0 - reference.mean.to(device)) / reference.std.to(device)
            if not torch.equal(active_lease.tensor, expected):
                raise AssertionError(
                    f"staged frame {frame_idx} differs from direct CUDA preprocessing"
                )
    finally:
        if active_lease is not None:
            active_lease.release()
        torch.cuda.synchronize(device)
        stager.close()
        lazy_source.close()
        reference.close()

    stats = stager.stats()
    expected_bytes = stats.capacity * lazy_source.metadata.video_height * lazy_source.metadata.video_width * 3
    if stats.pinned_host_bytes != expected_bytes:
        raise AssertionError("each pinned slot must hold one native uint8 RGB frame")
    if stats.maximum_ready_depth > stats.capacity:
        raise AssertionError("GPU staging exceeded its slot capacity")
    if stats.staged_frames < frame_count:
        raise AssertionError("GPU staging did not process every requested frame")
    if stats.transfer_count < stats.staged_frames:
        raise AssertionError("GPU transfer timings are incomplete")

    print(
        json.dumps(
            {
                "status": "passed",
                "frames_compared": frame_count,
                "stats": asdict(stats),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
