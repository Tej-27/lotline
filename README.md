# Lotline

Lotline uses YOLOv8n and OpenCV to estimate which parking bays are free or occupied in fixed-camera video. Draw the bays once in the browser editor, run the tracker on a clip, and get an annotated MP4 and a frame-by-frame occupancy CSV.

**[Open the live Streamlit app](https://lotline-tej27.streamlit.app/).** Use the **Live demo** tab to upload an MP4 and watch YOLO detect vehicles. Add a bay layout if you also want parking occupancy counts.

## Before and after

![Animated replay of nine parking bays before and after adding empty-bay references. At 4 seconds, the original tracker marks P7 and P9 occupied. The updated tracker correctly marks both bays free.](media/before-after.gif)

The replay uses Lotline's frame-by-frame predictions from the same 14.4-second CCTV clip. Both runs use the same YOLO weights and bay layout. Adding empty-bay references raised free-bay recall from **62.5% to 93.8%** on 16 manually labeled free examples. [Before CSV](evaluation/before-reference-occupancy.csv) · [After CSV](evaluation/sample-occupancy.csv)

## Quick start

1. Open [index.html](index.html) in a desktop browser to try the five-bay simulation. Select **Open parking video** to calibrate your own footage.
2. Pause on a clear frame. Click four corners around each bay in perimeter order and select **Export spaces**. The order in which you mark bays determines their IDs.
3. Set up Python and run the tracker from the repository root. The commands below use PowerShell. Python 3.13.9 was used for the verified Windows run.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tracker.py lot.mp4 spaces.json --show-detections
```

The first run downloads the pretrained YOLOv8n weights. Pass `--model path/to/yolov8n.pt` to use a local copy. The project uses pretrained vehicle classes and does not require training or a GPU. The video shows bay outlines, counts, and optional confidence scores for detections assigned to bays. The CSV records each frame, timestamp, bay state, and total counts in the `results` directory by default.

## Streamlit interface

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

**Sample replay** lets you scrub through the recorded nine-bay predictions and compare them with the earlier run. In **Live demo**, upload an MP4 and watch the annotated frames update as YOLO processes the clip. After the run, play the full annotated video or download it with the per-frame vehicle counts. To measure occupancy, add a layout from the downloadable bay editor. That run reports the free and occupied bays in the results CSV.

## How the tracker works

- **Vehicle detection.** YOLO finds cars, trucks, buses, and motorcycles. Lotline checks a point near the bottom of each box against the marked parking polygons.
- **Occupancy confirmation.** With detection alone, a bay needs one continuous second of hits to become occupied and two continuous seconds without hits to become free. A bay starts as unknown. The `--arrival`, `--departure`, and `--conf` options control this behavior.
- **Optional empty-bay references.** Supply a JSON map of bay IDs to timestamps where those bays are visibly empty. Lotline compares the pavement in each calibrated bay against the reference, allowing a clear match to confirm vacancy within 0.1 seconds. A YOLO match with changed pavement confirms occupancy within 0.2 seconds. When the pavement differs and no vehicle is detected, the tracker holds the last confirmed state. For reference frames from a separate recording with identical camera framing, use `--reference-video`.

## Reproduce the parking lot run

Download the original [parking CCTV sample from ParkingSpaceDetector](https://github.com/sanjarbek1030/ParkingSpaceDetector/blob/main/parking_cctv.mp4) as `parking-cctv.mp4`. The sample preparation step resizes it to 1280 × 720 and keeps every third frame. The evaluated clip runs for about 14.4 seconds and has 144 frames.

```powershell
.\.venv\Scripts\python.exe prepare_sample.py parking-cctv.mp4 lotline-sample.mp4
.\.venv\Scripts\python.exe tracker.py lotline-sample.mp4 examples/spaces.json --empty-references examples/empty-references.json --show-detections --output results-sample
```

The [original layout](examples/spaces-original.json), [P5-only layout](examples/spaces-p5.json), and [audited layout](examples/spaces.json) reproduce the three earlier runs when passed to the tracker without `--empty-references`.

## What changed during evaluation

1. **Initial run.** Nine foreground bays were marked and analyzed on real footage. On the original overlay, a detection from a truck parked behind P5 incorrectly marked P5 occupied.
2. **P5 correction.** Moving P5's rear edge forward removed the truck match. At 3.10 seconds P5 was correctly free, and at 6.41 seconds Lotline confirmed the car that parked there.
3. **Row audit.** Checking the other eight bays revealed back-row matches in P2, P6, P7, and P9. The updated polygons removed those matches. P2 stopped showing occupied while empty, and P9 confirmed occupancy about 0.60 seconds later. P6 and P7 retained their occupancy timelines.
4. **Free-bay improvement.** Shorter detection-only vacancy delays increased false vacancies. Adding pavement references for five bays let Lotline confirm free bays faster and improved both free-bay recall and precision on the labeled sample.
5. **Windows verification.** A fresh Python environment passed its dependency check. The test processed all 144 frames from the moved project folder, produced a readable video, and generated a CSV identical to the prior run.

## Accuracy on the sample

Nine bays were manually labeled at ten timestamps, giving 90 occupancy labels. An unknown prediction counted as incorrect. The labels contain 16 free examples and 74 occupied examples.

| Configuration | Overall accuracy | Free recall | Free precision |
| --- | ---: | ---: | ---: |
| Original layout | 71/90 (78.9%) | 7/16 (43.8%) | 7/11 (63.6%) |
| P5-only correction | 73/90 (81.1%) | 10/16 (62.5%) | 10/15 (66.7%) |
| Row audit | 71/90 (78.9%) | 10/16 (62.5%) | 10/16 (62.5%) |
| Row audit with empty references | **80/90 (88.9%)** | **15/16 (93.8%)** | **15/18 (83.3%)** |

Free recall is the share of actual free bays correctly marked free. Free precision is the share of free predictions that were correct. These results measure bay occupancy on one clip used to calibrate the system. They do not measure YOLO's bounding-box accuracy or performance on unseen cameras. P4 still showed missed detections, including a false vacancy near the end.

- [Manual labels and three baseline runs](evaluation/baseline-labels.csv)
- [Per-label comparison before and after adding empty references](evaluation/free-reference-comparison.csv)
- [Frame-by-frame output for the final sample run](evaluation/sample-occupancy.csv)

The sample footage is linked above. The repository includes source code, bay layouts, reference timestamps, and CSV results. Videos, model weights, and local environment files are kept outside Git.
