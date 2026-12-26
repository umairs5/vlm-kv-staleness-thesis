"""Loader #3: Selective OVO-Bench Real-Time Visual Perception loader (NO 44GB/144GB full download).

Key design:
  - Downloads ONLY the 918 KB annotation file `ovo_bench_new.json` from GitHub.
  - Filters strictly to Real-Time Visual Perception tasks from Proposal Section 4:
      * Readout tasks : OJR (Object), ATR (Attribute), OCR (OCR)
      * Spatial tasks : STU (Spatial Understanding)
      * Optional extra: ACR (Action), FPD (Future Perception)
    and tags `Ego4D/` clips as `camera_motion = "moving"`.
  - Streams ONLY a bounded subset of matching `.mp4` clips directly from Hugging Face's
    `JoeLeelyf/OVO-Bench/resolve/main/src_videos.tar.partaa` (uncompressed tar stream)
    stopping as soon as `max_videos` or `max_download_mb` is reached — never downloading
    the full 44 GB / 144 GB archive!
  - Also supports loading from any local/Drive folder containing pre-extracted OVO-Bench `.mp4` clips.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tarfile
from typing import Any, Optional, Sequence
import urllib.request

from PIL import Image

from ..runner import FramePairSample


OVO_ANNOTATIONS_URL = "https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/main/data/ovo_bench_new.json"
OVO_SRC_TAR_PARTAA_URL = "https://huggingface.co/datasets/JoeLeelyf/OVO-Bench/resolve/main/src_videos.tar.partaa"

OVO_READOUT_TASKS: tuple[str, ...] = ("OJR", "ATR", "OCR")
OVO_SPATIAL_TASKS: tuple[str, ...] = ("STU",)
OVO_ALL_RT_TASKS: tuple[str, ...] = ("OJR", "ATR", "OCR", "STU", "ACR", "FPD")

_OPTION_LETTERS = ("A", "B", "C", "D", "E", "F")


def download_ovo_annotations(
    dest_path: str | Path = Path("data") / "ovo_bench" / "ovo_bench_new.json",
    url: str = OVO_ANNOTATIONS_URL,
) -> Path:
    """Download the lightweight (~918 KB) OVO-Bench annotation JSON if not cached locally."""
    out = Path(dest_path)
    if out.exists() and out.stat().st_size > 10_000:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "vlm-kv-staleness-thesis/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        out.write_bytes(resp.read())
    print(f"[OVO-Bench] Saved annotations ({out.stat().st_size / 1e3:.1f} KB) -> {out}")
    return out


def filter_rt_annotations(
    annotations_path: str | Path,
    tasks: Sequence[str] = (*OVO_READOUT_TASKS, *OVO_SPATIAL_TASKS),
    sources: Optional[Sequence[str]] = None,
) -> list[dict[str, Any]]:
    """Filter `ovo_bench_new.json` to target Real-Time Visual Perception tasks & video sources."""
    data = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
    task_set = set(tasks)
    src_set = set(sources) if sources is not None else None
    filtered: list[dict[str, Any]] = []
    for entry in data:
        if entry.get("task") not in task_set:
            continue
        if "realtime" not in entry or "video" not in entry:
            continue
        vid_src = str(entry["video"]).split("/")[0]
        if src_set is not None and vid_src not in src_set:
            continue
        filtered.append(entry)
    return filtered


def _normalize_tar_video_relpath(member_name: str) -> str:
    """Normalize tar member path like './src_videos/Ego4D/foo.mp4' -> 'Ego4D/foo.mp4'."""
    name = member_name.lstrip("./")
    if name.startswith("src_videos/"):
        name = name[len("src_videos/") :]
    return name


def stream_ovo_bench_subset(
    videos_dir: str | Path = Path("data") / "ovo_bench" / "videos",
    annotations_path: str | Path = Path("data") / "ovo_bench" / "ovo_bench_new.json",
    tasks: Sequence[str] = (*OVO_READOUT_TASKS, *OVO_SPATIAL_TASKS),
    max_videos: int = 12,
    max_download_mb: float = 450.0,
    max_single_clip_mb: float = 80.0,
    tar_url: str = OVO_SRC_TAR_PARTAA_URL,
) -> list[Path]:
    """Stream ONLY a small subset of matching RT clips from `src_videos.tar.partaa` (never downloads 44 GB).

    Stops immediately once `max_videos` matching clips are saved OR `max_download_mb` of stream
    has been scanned. Already-downloaded clips in `videos_dir` count toward `max_videos`.
    """
    ann_path = download_ovo_annotations(annotations_path)
    entries = filter_rt_annotations(ann_path, tasks=tasks)
    target_videos = {str(e["video"]) for e in entries}

    out_root = Path(videos_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for rel in sorted(target_videos):
        candidate = out_root / rel
        if candidate.exists() and candidate.stat().st_size > 10_000:
            saved.append(candidate)
    if len(saved) >= max_videos:
        print(f"[OVO-Bench] Already have {len(saved)} >= {max_videos} matching clips in {out_root}.")
        return saved[:max_videos]

    max_bytes = int(max_download_mb * 1024 * 1024)
    max_clip_bytes = int(max_single_clip_mb * 1024 * 1024)
    bytes_scanned = 0

    print(
        f"[OVO-Bench] Streaming selective RT clips from {tar_url} "
        f"(budget: max_videos={max_videos}, max_download_mb={max_download_mb:.0f} MB)..."
    )
    req = urllib.request.Request(tar_url, headers={"User-Agent": "vlm-kv-staleness-thesis/1.0"})
    resp = urllib.request.urlopen(req, timeout=60)
    try:
        with tarfile.open(fileobj=resp, mode="r|") as tf:
            for member in tf:
                bytes_scanned += 512 + member.size
                if not member.isfile():
                    continue
                rel = _normalize_tar_video_relpath(member.name)
                if rel in target_videos and member.size <= max_clip_bytes:
                    dest_file = out_root / rel
                    if not (dest_file.exists() and dest_file.stat().st_size == member.size):
                        dest_file.parent.mkdir(parents=True, exist_ok=True)
                        src_f = tf.extractfile(member)
                        if src_f is not None:
                            with dest_file.open("wb") as out_f:
                                while True:
                                    buf = src_f.read(1024 * 1024)
                                    if not buf:
                                        break
                                    out_f.write(buf)
                    if dest_file not in saved:
                        saved.append(dest_file)
                        print(
                            f"  [{len(saved)}/{max_videos}] extracted {rel} "
                            f"({member.size / 1e6:.1f} MB; scanned {bytes_scanned / 1e6:.1f} MB)"
                        )
                if len(saved) >= max_videos or bytes_scanned >= max_bytes:
                    break
    except (tarfile.ReadError, EOFError):
        # Expected if we reach the end of partaa mid-member; keep all fully extracted clips.
        pass
    finally:
        resp.close()

    print(f"[OVO-Bench] Selective stream finished: {len(saved)} clips ready in {out_root}.")
    return saved


def extract_frame_pair_from_video(
    video_path: str | Path,
    timestamp_sec: float,
    delta_sec: float = 1.0,
) -> tuple[Image.Image, Image.Image]:
    """Extract `(Frame_{t - delta_sec}, Frame_t)` as PIL RGB images using OpenCV, PyAV, or ffmpeg."""
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    t2 = max(0.0, float(timestamp_sec))
    t1 = max(0.0, t2 - float(delta_sec))
    if t2 <= 0.0:
        t2 = float(delta_sec)

    # Backend 1: OpenCV (pre-installed on Colab)
    try:
        import cv2

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"cv2 failed to open {vpath}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            idx2 = min(max(1, int(round(t2 * fps))), max(1, total_frames - 1)) if total_frames > 0 else int(round(t2 * fps))
            idx1 = max(0, int(round(t1 * fps)))
            if idx1 == idx2 and idx2 > 0:
                idx1 = idx2 - 1

            def _read_at(idx: int) -> Image.Image:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    raise RuntimeError(f"cv2 could not read frame {idx} from {vpath}")
                return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

            return _read_at(idx1), _read_at(idx2)
        finally:
            cap.release()
    except ImportError:
        pass

    # Backend 2: PyAV
    try:
        import av

        def _grab_av(sec: float) -> Image.Image:
            with av.open(str(vpath)) as container:
                stream = container.streams.video[0]
                target_pts = int(sec / float(stream.time_base))
                container.seek(target_pts, stream=stream, backward=True, any_frame=False)
                last_img = None
                for frame in container.decode(stream):
                    last_img = frame.to_image().convert("RGB")
                    if frame.time is not None and frame.time >= sec:
                        return last_img
                if last_img is None:
                    raise RuntimeError(f"PyAV decoded zero frames from {vpath}")
                return last_img

        return _grab_av(t1), _grab_av(t2)
    except ImportError:
        pass

    # Backend 3: ffmpeg CLI fallback
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out1 = Path(tmp) / "f1.png"
        out2 = Path(tmp) / "f2.png"
        for ts, out_p in ((t1, out1), (t2, out2)):
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{ts:.3f}", "-i", str(vpath), "-frames:v", "1", "-q:v", "2", str(out_p)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        return Image.open(out1).convert("RGB"), Image.open(out2).convert("RGB")


def format_ovo_mcq_prompt(question: str, options: Sequence[str]) -> str:
    """Format an OVO-Bench multiple-choice question for concise greedy VLM answering."""
    lines = [f"Question: {question}", "Options:"]
    for idx, opt in enumerate(options):
        letter = _OPTION_LETTERS[idx] if idx < len(_OPTION_LETTERS) else str(idx)
        lines.append(f"{letter}. {opt}")
    valid = ", ".join(_OPTION_LETTERS[: len(options)])
    lines.append(f"Answer with only the option letter ({valid}).")
    return "\n".join(lines)


def load_ovo_bench_pairs(
    videos_dir: str | Path = Path("data") / "ovo_bench" / "videos",
    annotations_path: str | Path = Path("data") / "ovo_bench" / "ovo_bench_new.json",
    tasks: Sequence[str] = (*OVO_READOUT_TASKS, *OVO_SPATIAL_TASKS),
    frame_delta_sec: float = 1.0,
    max_pairs: int = 40,
    balance_question_types: bool = True,
) -> list[FramePairSample]:
    """Load `FramePairSample`s for locally available / streamed OVO-Bench Real-Time clips."""
    ann_path = download_ovo_annotations(annotations_path)
    entries = filter_rt_annotations(ann_path, tasks=tasks)
    vroot = Path(videos_dir)

    available_entries: list[tuple[dict[str, Any], Path]] = []
    for entry in entries:
        vpath = vroot / str(entry["video"])
        if vpath.exists() and vpath.stat().st_size > 10_000:
            available_entries.append((entry, vpath))

    if not available_entries:
        raise FileNotFoundError(
            f"No matching OVO-Bench video clips found under {vroot}. "
            "Run `stream_ovo_bench_subset(...)` first or point `--videos-dir` to your extracted clips."
        )

    if balance_question_types:
        readout_bucket = [ep for ep in available_entries if ep[0]["task"] in OVO_READOUT_TASKS]
        spatial_bucket = [ep for ep in available_entries if ep[0]["task"] in OVO_SPATIAL_TASKS]
        other_bucket = [
            ep for ep in available_entries
            if ep[0]["task"] not in OVO_READOUT_TASKS and ep[0]["task"] not in OVO_SPATIAL_TASKS
        ]
        # Interleave readout & spatial cleanly so small subsets cover both question types
        ordered: list[tuple[dict[str, Any], Path]] = []
        i = 0
        while len(ordered) < min(max_pairs, len(available_entries)):
            added_any = False
            for bucket in (readout_bucket, spatial_bucket, other_bucket):
                if i < len(bucket) and len(ordered) < max_pairs:
                    ordered.append(bucket[i])
                    added_any = True
            if not added_any:
                break
            i += 1
        selected = ordered
    else:
        selected = available_entries[:max_pairs]

    samples: list[FramePairSample] = []
    for entry, vpath in selected:
        task = str(entry["task"])
        qtype = "readout" if task in OVO_READOUT_TASKS else ("spatial" if task in OVO_SPATIAL_TASKS else task.lower())
        options = entry.get("options", [])
        prompt = format_ovo_mcq_prompt(str(entry["question"]), options) if options else str(entry["question"])
        gt_idx = entry.get("gt")
        gt_letter = _OPTION_LETTERS[int(gt_idx)] if (gt_idx is not None and int(gt_idx) < len(_OPTION_LETTERS)) else None
        vid_rel = str(entry["video"])
        is_ego4d = vid_rel.startswith("Ego4D/")

        try:
            f1, f2 = extract_frame_pair_from_video(
                video_path=vpath,
                timestamp_sec=float(entry["realtime"]),
                delta_sec=frame_delta_sec,
            )
        except Exception as exc:
            print(f"[OVO-Bench][WARN] Skipping id={entry['id']} ({vid_rel} @ {entry['realtime']}s): {exc}")
            continue

        samples.append(
            FramePairSample(
                pair_id=f"ovo_{task.lower()}_{entry['id']}",
                frame1=f1,
                frame2=f2,
                question=prompt,
                question_type=qtype,
                dataset="ovo_bench_rt",
                expected_change_pct=None,
                is_identical_control=False,
                metadata={
                    "ovo_id": entry["id"],
                    "ovo_task": task,
                    "video": vid_rel,
                    "video_source": vid_rel.split("/")[0],
                    "camera_motion": "moving" if is_ego4d else "mixed",
                    "realtime_sec": float(entry["realtime"]),
                    "frame_delta_sec": float(frame_delta_sec),
                    "gt_index": gt_idx,
                    "gt_letter": gt_letter,
                    "gt_answer_text": entry.get("answer"),
                },
            )
        )

    return samples
