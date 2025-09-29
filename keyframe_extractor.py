"""Intelligent storyboard keyframe extractor using OpenAI's API.

This script samples frames from a video, sends batches of frames to an
OpenAI multimodal model, and asks the model to select the most
representative keyframes. Selected frames can optionally be exported as
image files alongside a JSON manifest describing the selection.

Usage example:
    python keyframe_extractor.py input.mp4 --fps 0.5 --output-dir output
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import cv2  # type: ignore
from dotenv import load_dotenv
from openai import OpenAI


@dataclass
class SampledFrame:
    """Container for frame metadata and encoded payload."""

    index: int
    timestamp_s: float
    image_b64: str

    def as_user_content(self) -> List[dict]:
        return [
            {
                "type": "input_image",
                "image_base64": self.image_b64,
            },
            {
                "type": "text",
                "text": f"Frame {self.index} at {self.timestamp_s:.2f}s",
            },
        ]


def load_video_frames(
    video_path: Path,
    fps: float,
    max_frames: int | None = None,
) -> List[SampledFrame]:
    """Sample frames from a video at the requested FPS."""

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    native_fps = capture.get(cv2.CAP_PROP_FPS) or 0.0

    if fps <= 0:
        raise ValueError("fps must be greater than zero")

    frame_interval = 1 if native_fps == 0 else max(int(round(native_fps / fps)), 1)

    frames: List[SampledFrame] = []
    frame_index = 0
    sampled_index = 0

    while True:
        success, frame = capture.read()
        if not success:
            break

        if frame_index % frame_interval == 0:
            timestamp = frame_index / native_fps if native_fps else sampled_index / fps
            success, buffer = cv2.imencode(".jpg", frame)
            if not success:
                frame_index += 1
                continue
            encoded = base64.b64encode(buffer).decode("utf-8")
            frames.append(
                SampledFrame(
                    index=frame_index,
                    timestamp_s=timestamp,
                    image_b64=encoded,
                )
            )
            sampled_index += 1
            if max_frames and len(frames) >= max_frames:
                break

        frame_index += 1

    capture.release()
    return frames


def batched(items: Sequence[SampledFrame], batch_size: int) -> Iterable[Sequence[SampledFrame]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def build_response_schema(max_batch: int) -> dict:
    return {
        "name": "keyframe_selection",
        "schema": {
            "type": "object",
            "properties": {
                "frames": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "frame_index": {"type": "integer"},
                            "timestamp": {"type": "number"},
                            "keep": {"type": "boolean"},
                            "reason": {"type": "string"},
                        },
                        "required": ["frame_index", "timestamp", "keep"],
                        "additionalProperties": False,
                    },
                    "maxItems": max_batch,
                }
            },
            "required": ["frames"],
            "additionalProperties": False,
        },
        "strict": True,
    }


def analyze_frames(
    client: OpenAI,
    frames: Sequence[SampledFrame],
    model: str,
    batch_size: int = 8,
) -> List[dict]:
    """Ask the multimodal model to decide which frames to keep."""

    results: List[dict] = []
    schema = build_response_schema(batch_size)

    for batch in batched(frames, batch_size):
        user_content: List[dict] = []
        for frame in batch:
            user_content.extend(frame.as_user_content())

        response = client.responses.create(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "You are an assistant that selects cinematic keyframes for storyboarding. "
                                "Return JSON listing each frame index, timestamp, whether it should be kept, "
                                "and a short reason (max 25 words). Aim to keep only the most distinct shots."
                            ),
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
            response_format={"type": "json_schema", "json_schema": schema},
        )

        payload = json.loads(response.output_text)
        results.extend(payload.get("frames", []))

    return results


def export_frames(frames: Sequence[SampledFrame], selections: List[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    keep_lookup = {item["frame_index"]: item for item in selections if item.get("keep")}

    for frame in frames:
        if frame.index not in keep_lookup:
            continue
        filename = output_dir / f"frame_{frame.index:06d}.jpg"
        with open(filename, "wb") as f:
            f.write(base64.b64decode(frame.image_b64))
        manifest.append(
            {
                "frame_index": frame.index,
                "timestamp": frame.timestamp_s,
                "image": filename.name,
                "reason": keep_lookup[frame.index].get("reason", ""),
            }
        )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Intelligent video keyframe extractor")
    parser.add_argument("video", type=Path, help="Path to the input video file")
    parser.add_argument("--fps", type=float, default=1.0, help="Sampling rate for candidate frames")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI multimodal model")
    parser.add_argument("--batch-size", type=int, default=8, help="Number of frames per API request")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional hard limit on sampled frames")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to export selected keyframes and manifest",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv or sys.argv[1:])

    if not args.video.exists():
        print(f"Video file not found: {args.video}", file=sys.stderr)
        return 1

    print("Sampling frames...", file=sys.stderr)
    frames = load_video_frames(args.video, fps=args.fps, max_frames=args.max_frames)
    if not frames:
        print("No frames sampled from the video.", file=sys.stderr)
        return 1

    print(f"Sampled {len(frames)} frames. Contacting OpenAI...", file=sys.stderr)
    client = OpenAI()
    selections = analyze_frames(client, frames, model=args.model, batch_size=args.batch_size)

    selected_frames = [item for item in selections if item.get("keep")]
    print(f"Model selected {len(selected_frames)} keyframes.")

    if args.output_dir and selected_frames:
        export_frames(frames, selections, args.output_dir)
        print(f"Saved keyframes to {args.output_dir}")

    print(json.dumps(selections, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
