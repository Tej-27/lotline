"""Detect vehicles and optionally estimate bay occupancy in a video."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path


def contains(polygon, point):
    """Test a point against a convex, perimeter-ordered quadrilateral."""
    x, y = point
    sides = [(b[0]-a[0])*(y-a[1]) - (b[1]-a[1])*(x-a[0])
             for a, b in zip(polygon, polygon[1:] + polygon[:1])]
    return min(sides) >= 0 or max(sides) <= 0


def load_spaces(path):
    spaces = json.loads(path.read_text(encoding="utf-8-sig"))["spaces"]
    if not isinstance(spaces, list) or not spaces:
        raise ValueError("Define at least one parking space in the editor.")
    for polygon in spaces:
        if len(polygon) != 4 or any(len(p) != 2 or not all(
                isinstance(v, (int, float)) and 0 <= v <= 1 for v in p) for p in polygon):
            raise ValueError("Each space needs four normalized corners.")
        turns = []
        for i in range(4):
            a, b, c = [polygon[(i+j) % 4] for j in range(3)]
            turns.append((b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0]))
        if not (min(turns) > 0 or max(turns) < 0):
            raise ValueError("Click four corners in perimeter order.")
    return spaces


class SpaceState:
    def __init__(self):
        self.occupied = None
        self.candidate = None
        self.since = 0

    def update(self, seen, now, arrival, departure):
        if self.candidate != seen:
            self.candidate, self.since = seen, now
        if seen is not None and now - self.since >= (arrival if seen else departure):
            self.occupied = seen
        return self.occupied


def load_empty_references(config, video, spaces):
    """Read a rectified patch of pavement from each supplied empty frame."""
    import cv2
    import numpy as np

    times = json.loads(config.read_text(encoding="utf-8-sig"))
    if not isinstance(times, dict) or not times:
        raise ValueError("Empty references must map bay IDs to timestamps in seconds.")
    target = np.float32([[0, 0], [47, 0], [47, 63], [0, 63]])
    reference = cv2.VideoCapture(str(video))
    patches = {}
    try:
        fps = reference.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot read the reference video's frame rate.")
        bay_indices = {f"P{i+1}": i for i in range(len(spaces))}
        for bay, seconds in times.items():
            if (bay not in bay_indices or isinstance(seconds, bool) or
                    not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0):
                raise ValueError(f"Invalid empty reference for {bay}.")
            index = bay_indices[bay]
            frame_number = round(seconds * fps)
            reference.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ok, frame = reference.read()
            if not ok:
                raise ValueError(f"Cannot read the empty reference for {bay} at {seconds}s.")
            h, w = frame.shape[:2]
            corners = np.float32(spaces[index]) * np.float32([w, h])
            transform = cv2.getPerspectiveTransform(corners, target)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            patch = cv2.warpPerspective(gray, transform, (48, 64))[9:56, 8:40]
            patches[index] = patch.astype(np.float32)
    finally:
        reference.release()
    return patches


def run(args):
    import cv2
    import numpy as np
    from ultralytics import YOLO

    spaces = load_spaces(args.spaces) if args.spaces else []
    references = (load_empty_references(args.empty_references, args.reference_video or args.video, spaces)
                  if args.empty_references else {})
    model = YOLO(args.model)
    labels = ("car", "truck", "bus", "motorcycle")
    classes = [i for i, name in model.names.items() if name in labels]
    if not classes:
        raise ValueError("Model must contain vehicle classes.")
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Cannot read the first video frame.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video needs a readable frame rate.")
        h, w = frame.shape[:2]
        outlines = [np.rint(np.array(p) * [w-1, h-1]).astype(np.int32) for p in spaces]
        target = np.float32([[0, 0], [47, 0], [47, 63], [0, 63]])
        transforms = {i: cv2.getPerspectiveTransform(np.float32(spaces[i]) * np.float32([w, h]), target)
                      for i in references}
        args.output.mkdir(parents=True, exist_ok=True)
        video_path = args.output / "annotated.mp4"
        if args.video.resolve() == video_path.resolve():
            raise ValueError("Choose a different output directory from the input video.")
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w,h))
        if not writer.isOpened():
            raise RuntimeError("Could not open the MP4 encoder.")
        states = [SpaceState() for _ in spaces]
        if args.live_preview:
            previews = args.output / "preview"
            previews.mkdir(exist_ok=True)
        report_name = "occupancy.csv" if spaces else "vehicles.csv"
        header = (["free", "occupied", "unknown"] + [f"P{i+1}" for i in range(len(spaces))]
                  if spaces else ["vehicles", *labels])
        with (args.output / report_name).open("w", newline="") as stream:
            log = csv.writer(stream)
            log.writerow(["frame", "seconds", *header])
            index = 0
            while ok:
                now = index / fps
                result = model.predict(frame, classes=classes, conf=args.conf, verbose=False)[0]
                if references:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                seen = set()
                boxes = result.boxes.data.cpu().tolist()
                for box in boxes if spaces else ():
                    x1, y1, x2, y2, confidence, class_id = box
                    # A point near the tires approximates the vehicle's ground location.
                    anchor = ((x1+x2)/(2*w), (y1+0.85*(y2-y1))/h)
                    for i, polygon in enumerate(spaces):
                        if contains(polygon, anchor):
                            seen.add(i)
                            if args.show_detections:
                                color = (255, 225, 85)
                                top_left = (round(x1), round(y1))
                                cv2.rectangle(frame, top_left, (round(x2), round(y2)), color, 1)
                                cv2.putText(frame, f"{model.names[int(class_id)]} {confidence:.0%}",
                                            (top_left[0], max(14, top_left[1]-5)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
                            break
                values = []
                for i, (outline, state) in enumerate(zip(outlines, states)):
                    if i in references:
                        patch = cv2.warpPerspective(gray, transforms[i], (48, 64))[9:56, 8:40]
                        difference = patch - references[i]
                        # Remove uniform brightness shifts before comparing the pavement.
                        empty = np.mean(np.abs(difference - np.median(difference))) <= 8
                        signal = False if empty else (True if i in seen else None)
                        value = state.update(signal, now, min(args.arrival, 0.2), min(args.departure, 0.1))
                    else:
                        value = state.update(i in seen, now, args.arrival, args.departure)
                    name, color = {None: ("unknown", (170,170,170)), True: ("occupied", (45,105,245)),
                                   False: ("free", (80,210,110))}[value]
                    values.append(name)
                    cv2.polylines(frame, [outline], True, color, 2, cv2.LINE_AA)
                    center = tuple(outline.mean(axis=0).astype(int))
                    cv2.putText(frame, f"P{i+1} {name}", center, cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, color, 1, cv2.LINE_AA)
                if spaces:
                    counts = [values.count(name) for name in ("free", "occupied", "unknown")]
                    log.writerow([index, round(now, 3), *counts, *values])
                    summary = f"Free {counts[0]}   Occupied {counts[1]}   Unknown {counts[2]}"
                else:
                    detected = Counter(model.names[int(box[5])] for box in boxes)
                    log.writerow([index, round(now, 3), len(boxes), *[detected[label] for label in labels]])
                    frame = result.plot()
                    summary = f"Vehicles detected: {len(boxes)}"
                cv2.rectangle(frame, (0,0), (360,32), (28,28,28), -1)
                cv2.putText(frame, summary,
                            (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245,245,245), 1, cv2.LINE_AA)
                writer.write(frame)
                index += 1
                if args.live_preview and (index == 1 or index % 4 == 0):
                    preview = frame
                    if w > 900:
                        preview = cv2.resize(frame, (900, round(h*900/w)), interpolation=cv2.INTER_AREA)
                    pending = previews / "pending.jpg"
                    if cv2.imwrite(str(pending), preview, [cv2.IMWRITE_JPEG_QUALITY, 80]):
                        pending.replace(previews / f"{index:06d}.jpg")
                ok, frame = cap.read()
        print(f"Processed {index} frames. Results saved in {args.output.resolve()}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("spaces", type=Path, nargs="?", help="bay layout JSON for occupancy tracking")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--arrival", type=float, default=1.0, help="seconds to confirm arrival")
    parser.add_argument("--departure", type=float, default=2.0, help="seconds to confirm vacancy")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--show-detections", action="store_true",
                        help="draw YOLO boxes and scores for vehicles matched to a space")
    parser.add_argument("--empty-references", type=Path, help="JSON mapping bay IDs to empty-frame times")
    parser.add_argument("--reference-video", type=Path, help="separate fixed-camera video for the empty frames")
    parser.add_argument("--live-preview", action="store_true", help="write periodic preview frames")
    args = parser.parse_args()
    if args.reference_video and not args.empty_references:
        parser.error("--reference-video requires --empty-references.")
    if args.empty_references and not args.spaces:
        parser.error("--empty-references requires a bay layout.")
    if min(args.arrival, args.departure) < 0 or not 0 < args.conf <= 1:
        parser.error("Delays must be nonnegative and confidence must be in (0, 1].")
    run(args)
