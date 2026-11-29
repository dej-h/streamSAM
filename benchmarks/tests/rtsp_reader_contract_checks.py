"""Check latest-frame delivery, disconnects, and decoder errors.

The reader runs against the real OpenCV decoder on a prerecorded video.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from sam2.utils.rtsp_stream import (
    ReconnectBudget,
    RtspDisconnected,
    RtspFrameReader,
    RtspReaderError,
)


class _UnopenedCapture:
    def isOpened(self) -> bool:
        return False

    def read(self) -> tuple[bool, np.ndarray]:
        raise AssertionError("reader read from a capture that did not open")

    def get(self, _property_id: int) -> float:
        return 0.0

    def release(self) -> None:
        pass


class _GrayCapture(_UnopenedCapture):
    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        return True, np.zeros((4, 4), dtype=np.uint8)


def check_reconnect_budget() -> None:
    budget = ReconnectBudget(2)
    delays = [
        budget.next_delay_seconds(epoch_processed_frames=False),
        budget.next_delay_seconds(epoch_processed_frames=False),
        budget.next_delay_seconds(epoch_processed_frames=False),
    ]
    if delays != [1, 2, None]:
        raise AssertionError(f"reconnect budget did not stop an outage: {delays}")
    budget = ReconnectBudget(2)
    for _ in range(10):
        if budget.next_delay_seconds(epoch_processed_frames=True) != 1:
            raise AssertionError("a healthy epoch did not reset the reconnect budget")
    budget = ReconnectBudget(5)
    delays = [budget.next_delay_seconds(epoch_processed_frames=False) for _ in range(5)]
    if delays != [1, 2, 4, 8, 8]:
        raise AssertionError(f"reconnect backoff changed: {delays}")
    if ReconnectBudget(0).next_delay_seconds(epoch_processed_frames=True) is not None:
        raise AssertionError("zero reconnect attempts allowed a reconnect")


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    arguments = parse_arguments(argv)
    reference_capture = cv2.VideoCapture(str(arguments.video))
    if not reference_capture.isOpened():
        raise RuntimeError(f"could not open test video: {arguments.video}")
    frame_count = 0
    last_frame: np.ndarray | None = None
    try:
        while True:
            decoded, bgr = reference_capture.read()
            if not decoded:
                break
            frame_count += 1
            last_frame = bgr
    finally:
        reference_capture.release()
    if frame_count < 5 or last_frame is None:
        raise RuntimeError("test video needs at least five decoded frames")

    def open_fixture(_url: str, _backend: int, _params: list[int]) -> cv2.VideoCapture:
        if _params:
            raise AssertionError("default RTSP capture overrides backend timeouts")
        return cv2.VideoCapture(str(arguments.video))

    with RtspFrameReader(
        "rtsp://fixture/live", capacity=2, capture_factory=open_fixture
    ) as reader:
        deadline = time.monotonic() + 20.0
        while not reader.stats().disconnected:
            if time.monotonic() >= deadline:
                raise TimeoutError("fixture decoder did not finish")
            time.sleep(0.01)
        result = reader.read()
        stats = reader.stats()
        if result.decoded_sequence != frame_count - 1:
            raise AssertionError("reader did not return the latest decoded frame")
        if not np.array_equal(result.bgr, last_frame):
            raise AssertionError("reader changed the decoded frame")
        if stats.maximum_depth > 2 or stats.dropped_frames != frame_count - 1:
            raise AssertionError("reader did not bound and account for its queue")
        try:
            reader.read()
        except RtspDisconnected:
            pass
        else:
            raise AssertionError("reader hid the end of the camera epoch")

    with RtspFrameReader(
        "rtsp://fixture/live",
        capture_factory=lambda _url, _backend, _params: _UnopenedCapture(),
    ) as reader:
        try:
            reader.read(timeout_seconds=1.0)
        except RtspDisconnected:
            pass
        else:
            raise AssertionError("reader hid a failed stream open")

    def fail_open(url: str, _backend: int, _params: list[int]) -> cv2.VideoCapture:
        raise TypeError(f"capture factory rejected {url}")

    with RtspFrameReader(
        "rtsp://camera:secret@fixture/live", capture_factory=fail_open
    ) as reader:
        try:
            reader.read(timeout_seconds=1.0)
        except RtspDisconnected as error:
            raise AssertionError("reader reported a worker error as a disconnect") from error
        except RtspReaderError as error:
            cause = error.__cause__
            if not isinstance(cause, TypeError):
                raise AssertionError("reader dropped the worker exception") from error
            if "secret" in f"{error} {cause}" or "fixture/live" not in str(cause):
                raise AssertionError("worker exception kept the camera password") from error
        else:
            raise AssertionError("reader hid its decoder error")

    with RtspFrameReader(
        "rtsp://fixture/live",
        capture_factory=lambda _url, _backend, _params: _GrayCapture(),
    ) as reader:
        try:
            reader.read(timeout_seconds=1.0)
        except RtspReaderError as error:
            if not isinstance(error.__cause__, ValueError):
                raise AssertionError("reader dropped the frame-format error") from error
        else:
            raise AssertionError("reader accepted a non-BGR frame")

    def fail_with_os_error(url: str, _backend: int, _params: list[int]) -> cv2.VideoCapture:
        raise OSError(22, f"capture rejected {url}", url)

    with RtspFrameReader(
        "rtsp://camera:secret@fixture/live", capture_factory=fail_with_os_error
    ) as reader:
        try:
            reader.read(timeout_seconds=1.0)
        except RtspReaderError as error:
            cause = error.__cause__
            assert isinstance(cause, OSError)
            assert "secret" not in f"{cause.args} {cause.filename} {cause.strerror}"
            assert "fixture/live" in str(cause)
        else:
            raise AssertionError("reader hid its structured decoder error")

    def fail_with_cv_error(url: str, _backend: int, _params: list[int]) -> cv2.VideoCapture:
        error = cv2.error(f"capture rejected {url}")
        error.msg = error.err = f"failed to read {url}"
        raise error

    with RtspFrameReader(
        "rtsp://camera:secret@fixture/live", capture_factory=fail_with_cv_error
    ) as reader:
        try:
            reader.read(timeout_seconds=1.0)
        except RtspReaderError as error:
            cause = error.__cause__
            assert isinstance(cause, cv2.error)
            assert "secret" not in f"{cause.args} {cause.msg} {cause.err}"
            assert "fixture/live" in cause.msg
        else:
            raise AssertionError("reader hid its OpenCV decoder error")

    configured_parameters: list[int] = []

    def open_with_override(
        _url: str, _backend: int, parameters: list[int]
    ) -> cv2.VideoCapture:
        configured_parameters.extend(parameters)
        return cv2.VideoCapture(str(arguments.video))

    with RtspFrameReader(
        "rtsp://fixture/live",
        read_timeout_seconds=2.5,
        capture_factory=open_with_override,
    ) as reader:
        reader.read()
    if configured_parameters != [cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2500]:
        raise AssertionError("a read override changed other backend defaults")
    try:
        with RtspFrameReader(
            "rtsp://fixture/live",
            read_timeout_seconds=0.0005,
            capture_factory=open_fixture,
        ):
            raise AssertionError("reader accepted a timeout that converts to zero")
    except ValueError:
        pass
    check_reconnect_budget()
    print(
        json.dumps(
            {
                "status": "passed",
                "decoded_frames": frame_count,
                "dropped_frames": stats.dropped_frames,
                "maximum_depth": stats.maximum_depth,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
