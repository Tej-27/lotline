"""Resize the source sample and keep every third frame for the evaluation."""
import argparse
from pathlib import Path

import cv2


def prepare(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a different output path from the source video.")
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            raise ValueError("Cannot open the source video or determine its frame rate.")
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / 3, (1280, 720))
        if not writer.isOpened():
            raise RuntimeError("Cannot open the output video.")
        index = 0
        written = 0
        while capture.grab():
            if index % 3 == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"Cannot decode source frame {index}.")
                writer.write(cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA))
                written += 1
            index += 1
        if not written:
            raise ValueError("The source video contains no readable frames.")
        print(f"Wrote {written} frames at {fps / 3:.2f} fps to {destination}")
    finally:
        capture.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
