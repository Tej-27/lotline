"""Streamlit interface for replaying and running Lotline."""
import csv
import io
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import cv2
import imageio_ffmpeg
import streamlit as st

from tracker import load_spaces


ROOT = Path(__file__).resolve().parent
COLORS = {"free": "Free", "occupied": "Occupied", "unknown": "Unknown"}
st.set_page_config(page_title="Lotline | Parking occupancy", page_icon=":material/local_parking:",
                   layout="wide")
st.html(ROOT / "streamlit.css")


@st.cache_data
def sample_rows(name):
    with (ROOT / "evaluation" / name).open(newline="") as file:
        return list(csv.DictReader(file))


@st.cache_resource
def inference_lock():
    return Lock()


def stats(row):
    cards = "".join(
        f'<div class="metric {state}"><span><i></i>{label}</span>'
        f'<strong>{int(row[state]):02d}</strong></div>'
        for state, label in COLORS.items()
    )
    st.html(f'<div class="metrics">{cards}</div>')


def timeline(rows):
    last = float(rows[-1]["seconds"])
    timestamp = st.slider("Playback position", min_value=0.0, max_value=last,
                          value=min(4.0, last), step=0.1, format="%.1f s")
    index = min(range(len(rows)), key=lambda i: abs(float(rows[i]["seconds"]) - timestamp))
    return index


def bay_panel(row, heading, subtitle):
    ids = [key for key in row if key.startswith("P") and key[1:].isdigit()]
    bays = "".join(
        f'<div class="bay {row[key]}" aria-label="{key} {COLORS[row[key]]}">'
        f'<span>{key}</span><i></i><small>{COLORS[row[key]]}</small></div>'
        for key in ids
    )
    st.html(f"""
        <section class="lot">
          <div class="lot-title"><div><h3>{heading}</h3><p>{subtitle}</p></div>
          <span class="clock">{float(row["seconds"]):05.2f} s</span></div>
          <div class="bays">{bays}</div>
          <div class="lane"></div>
        </section>
    """)


def replay():
    after = sample_rows("sample-occupancy.csv")
    before = sample_rows("before-reference-occupancy.csv")
    lead, toggles = st.columns([3, 1], vertical_alignment="center")
    with lead:
        st.html('<div class="section-title"><h2>Sample replay</h2>'
                '<p>Recorded predictions from a 14.4-second CCTV clip.</p></div>')
    with toggles:
        compare = st.toggle("Compare before and after", value=False)
    index = timeline(after)
    stats(after[index])
    bay_panel(after[index], "Nine-bay lot", "YOLO + empty-bay references")
    if compare:
        bay_panel(before[index], "Before empty-bay references", "YOLO with detection timers")
    st.html("""
        <div class="footnote"><span>FREE-BAY RECALL</span><strong>62.5% → 93.8%</strong>
        <p>Measured on 16 labeled free bays from this clip.</p></div>
    """)
    st.caption("This replay uses recorded output. Open Live demo to run YOLO on a new clip.")


def analyze_video(video, layout, empty_references, on_preview, on_encoding):
    with TemporaryDirectory(prefix="lotline-") as folder:
        directory = Path(folder)
        clip = directory / "input.mp4"
        clip.write_bytes(video.getbuffer())
        layout_path = directory / "spaces.json"
        if layout:
            layout_path.write_bytes(layout.getbuffer())
            try:
                bays = load_spaces(layout_path)
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise ValueError("Use a valid spaces.json exported by the Lotline editor.") from error
            if len(bays) > 50:
                raise ValueError("For this interface, mark at most 50 bays.")

        capture = cv2.VideoCapture(str(clip))
        try:
            frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if not capture.isOpened() or not (frames > 0 and width > 0 and height > 0):
                raise ValueError("Use a readable fixed-camera MP4 video.")
            if frames > 900 or width * height > 1920 * 1080:
                raise ValueError("Use a clip with at most 900 frames and up to 1080p resolution.")
        finally:
            capture.release()

        command = [sys.executable, str(ROOT / "tracker.py"), str(clip)]
        if layout:
            command.append(str(layout_path))
        command.extend(["--output", str(directory), "--show-detections", "--live-preview"])
        if empty_references:
            reference_path = directory / "references.json"
            reference_path.write_bytes(empty_references.getbuffer())
            command.extend(["--empty-references", str(reference_path)])
        with inference_lock(), (directory / "tracker.log").open("wb") as log:
            environment = os.environ.copy()
            environment.setdefault("OMP_NUM_THREADS", "2")
            with subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  env=environment) as worker:
                deadline = time.monotonic() + 300
                latest = None
                try:
                    while worker.poll() is None:
                        snapshots = (directory / "preview").glob("[0-9]*.jpg")
                        newest = max(snapshots, default=None)
                        if newest is not None and newest != latest:
                            latest = newest
                            on_preview(latest.read_bytes(), int(latest.stem), int(frames))
                        if time.monotonic() >= deadline:
                            raise ValueError("Analysis timed out. Try a shorter clip.")
                        time.sleep(0.15)
                finally:
                    if worker.poll() is None:
                        worker.kill()
            if worker.returncode:
                raise ValueError("Lotline could not process this clip. Check the MP4, bay layout, "
                                 "and optional reference timestamps.")

        on_encoding()
        browser_video = directory / "preview.mp4"
        try:
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
                            "-i", str(directory / "annotated.mp4"), "-an", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(browser_video)],
                           capture_output=True, check=True, timeout=90)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise ValueError("The tracker ran, but the annotated video could not be encoded "
                             "for browser playback.") from error
        report_name = "occupancy.csv" if layout else "vehicles.csv"
        return browser_video.read_bytes(), (directory / report_name).read_bytes(), report_name


def analyze_page():
    st.html('<div class="section-title"><h2>Live video demo</h2>'
            '<p>Upload an MP4 and watch YOLO mark vehicles as it processes your clip.</p></div>')
    with st.form("analyze"):
        video = st.file_uploader("Parking video", type=["mp4"], help="Up to 1080p and 900 frames.")
        with st.expander("Optional · Track parking-bay occupancy"):
            st.caption("Add a layout exported from the bay editor to count free and occupied spaces.")
            layout_col, ref_col = st.columns(2)
            with layout_col:
                layout = st.file_uploader("Bay layout", type=["json"], help="The exported spaces.json file.")
            with ref_col:
                references = st.file_uploader("Empty references", type=["json"],
                                              help='Map bay IDs to empty times, such as {"P2": 1.0}.')
        submit = st.form_submit_button("Run live demo", type="primary", icon=":material/play_arrow:")
    st.download_button("Download bay editor", data=(ROOT / "index.html").read_bytes(),
                       file_name="lotline-editor.html", mime="text/html", icon=":material/download:")

    if submit:
        st.session_state.pop("lotline_result", None)
        if video is None:
            st.warning("Upload an MP4 to start the live demo.")
        elif references and not layout:
            st.warning("Upload a bay layout to use empty-bay references.")
        else:
            progress = st.progress(0, text="Loading YOLO…")
            preview = st.empty()

            def show_frame(image, frame, total):
                progress.progress(min(frame / total, 1.0), text=f"Running YOLO · frame {frame} of {total}")
                preview.image(image, width="stretch")

            try:
                st.session_state.lotline_result = analyze_video(
                    video, layout, references, show_frame,
                    lambda: progress.progress(1.0, text="Encoding the annotated video…"),
                )
            except ValueError as error:
                st.error(str(error))
            finally:
                progress.empty()
                preview.empty()

    if "lotline_result" in st.session_state:
        mp4, report, report_name = st.session_state.lotline_result
        rows = list(csv.DictReader(io.StringIO(report.decode("utf-8"))))
        st.subheader("Analysis results")
        if report_name == "occupancy.csv":
            st.caption(f"{len(rows)} frames analyzed. Counts shown for the final frame.")
            stats(rows[-1])
        else:
            st.caption(f"{len(rows)} frames analyzed. Upload a bay layout to measure occupancy.")
            st.metric("Peak vehicles detected in a frame", max(int(row["vehicles"]) for row in rows))
        st.video(mp4, format="video/mp4")
        csv_col, video_col = st.columns(2)
        csv_col.download_button("Download results CSV", report, report_name, "text/csv")
        video_col.download_button("Download annotated video", mp4, "annotated.mp4", "video/mp4")


st.html("""
    <header class="brand"><span class="brand-mark">P</span><strong>Lotline</strong></header>
    <div class="hero"><h1>Parking occupancy</h1>
    <p>See which bays are free, or analyze a fixed-camera clip with YOLO.</p></div>
""")
sample_tab, analyze_tab = st.tabs(["Sample replay", "Live demo"])
with sample_tab:
    replay()
with analyze_tab:
    analyze_page()
