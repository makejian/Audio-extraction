import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np
import soundfile as sf

from cat_meow_classifier import MeowClassifier, TrainConfig


@dataclass
class Segment:
    start: float
    end: float
    rms: float


@dataclass
class Config:
    sample_rate: int
    min_duration: float
    max_duration: float
    max_silence: float
    rms_threshold: float
    padding: float


DEFAULT_CONFIG = Config(
    sample_rate=22050,
    min_duration=0.5,
    max_duration=5.0,
    max_silence=0.6,
    rms_threshold=0.01,
    padding=0.2,
)


def load_audio(path: Path, sample_rate: int) -> Tuple[np.ndarray, int]:
    audio, sr = librosa.load(path, sr=sample_rate, mono=True)
    return audio, sr


def compute_rms(audio: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    return rms


def detect_non_silent_intervals(
    audio: np.ndarray,
    sample_rate: int,
    rms_threshold: float,
    min_duration: float,
    max_silence: float,
) -> List[Tuple[int, int]]:
    frame_length = int(0.05 * sample_rate)
    hop_length = int(0.01 * sample_rate)

    rms = compute_rms(audio, frame_length, hop_length)
    is_loud = rms >= rms_threshold

    intervals = []
    current_start = None
    silence_frames = 0

    for idx, loud in enumerate(is_loud):
        if loud:
            if current_start is None:
                current_start = idx
            silence_frames = 0
        else:
            if current_start is not None:
                silence_frames += 1
                if silence_frames * hop_length / sample_rate >= max_silence:
                    end_frame = idx - silence_frames + 1
                    intervals.append((current_start, end_frame))
                    current_start = None
                    silence_frames = 0

    if current_start is not None:
        intervals.append((current_start, len(is_loud) - 1))

    samples_per_frame = hop_length
    filtered_intervals = []
    for start_frame, end_frame in intervals:
        start_sample = start_frame * samples_per_frame
        end_sample = min(len(audio), end_frame * samples_per_frame)
        duration = (end_sample - start_sample) / sample_rate
        if duration >= min_duration:
            filtered_intervals.append((start_sample, end_sample))
    return filtered_intervals


def merge_intervals(intervals: List[Tuple[int, int]], padding_samples: int) -> List[Tuple[int, int]]:
    if not intervals:
        return []

    merged = []
    current_start, current_end = intervals[0]

    for start, end in intervals[1:]:
        if start <= current_end + padding_samples:
            current_end = max(current_end, end)
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end

    merged.append((current_start, current_end))
    return merged


def split_intervals(
    intervals: List[Tuple[int, int]],
    sample_rate: int,
    max_duration: float,
) -> List[Tuple[int, int]]:
    max_samples = int(max_duration * sample_rate)
    if max_samples <= 0:
        return intervals

    split = []
    for start, end in intervals:
        current_start = start
        while current_start < end:
            current_end = min(end, current_start + max_samples)
            split.append((current_start, current_end))
            current_start = current_end
    return split


def build_fixed_intervals(audio: np.ndarray, sample_rate: int, fixed_duration: float) -> List[Tuple[int, int]]:
    fixed_samples = int(fixed_duration * sample_rate)
    if fixed_samples <= 0:
        return []

    intervals: List[Tuple[int, int]] = []
    current_start = 0
    total = len(audio)
    while current_start < total:
        current_end = min(total, current_start + fixed_samples)
        intervals.append((current_start, current_end))
        current_start = current_end
    return intervals


def extract_segments(
    audio: np.ndarray,
    intervals: List[Tuple[int, int]],
    sample_rate: int,
    padding: float,
    min_duration: float,
) -> List[Segment]:
    padding_samples = int(padding * sample_rate)
    segments = []
    for start_sample, end_sample in intervals:
        start_sample = max(0, start_sample - padding_samples)
        end_sample = min(len(audio), end_sample + padding_samples)
        duration = (end_sample - start_sample) / sample_rate
        if duration < min_duration:
            continue
        segment_audio = audio[start_sample:end_sample]
        rms = float(np.sqrt(np.mean(segment_audio**2))) if len(segment_audio) else 0.0
        segments.append(Segment(start=start_sample / sample_rate, end=end_sample / sample_rate, rms=rms))
    return segments


def save_segments(
    audio: np.ndarray,
    segments: List[Segment],
    output_dir: Path,
    base_name: str,
    sample_rate: int,
) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []
    for idx, segment in enumerate(segments, start=1):
        start_sample = int(segment.start * sample_rate)
        end_sample = int(segment.end * sample_rate)
        segment_audio = audio[start_sample:end_sample]
        output_path = output_dir / f"{base_name}.{idx:03d}.wav"
        sf.write(output_path, segment_audio, sample_rate)
        output_paths.append(output_path)
    return output_paths


def analyze_audio(path: Path, config: Config, output_dir: Path | None) -> dict:
    audio, sr = load_audio(path, config.sample_rate)
    intervals = detect_non_silent_intervals(
        audio,
        sr,
        config.rms_threshold,
        config.min_duration,
        config.max_silence,
    )
    padding_samples = int(config.padding * sr)
    merged = merge_intervals(intervals, padding_samples)
    segments = extract_segments(audio, merged, sr, config.padding, config.min_duration)

    output_paths = []
    if output_dir is not None:
        output_paths = save_segments(audio, segments, output_dir, path.stem, sr)

    return {
        "file": str(path),
        "sample_rate": sr,
        "segment_count": len(segments),
        "segments": [segment.__dict__ for segment in segments],
        "output_files": [str(p) for p in output_paths],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract cat meow segments from audio or video (audio track).",
    )
    parser.add_argument("input", nargs="?", help="Path to a single audio/video file")
    parser.add_argument("--input-dir", help="Batch process all media files in this directory")
    parser.add_argument("--input-url", help="Direct video/audio URL to download and process")
    parser.add_argument("--output-dir", default="outputs", help="Directory to write segments")
    parser.add_argument("--no-save", action="store_true", help="Only analyze, do not save audio segments")
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download URLs to _downloads without processing",
    )
    parser.add_argument(
        "--process-only",
        action="store_true",
        help="Only process files in _downloads without downloading",
    )
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_CONFIG.sample_rate)
    parser.add_argument("--min-duration", type=float, default=DEFAULT_CONFIG.min_duration)
    parser.add_argument("--max-duration", type=float, default=DEFAULT_CONFIG.max_duration)
    parser.add_argument("--max-silence", type=float, default=DEFAULT_CONFIG.max_silence)
    parser.add_argument("--rms-threshold", type=float, default=DEFAULT_CONFIG.rms_threshold)
    parser.add_argument("--padding", type=float, default=DEFAULT_CONFIG.padding)
    parser.add_argument(
        "--extensions",
        default=".wav,.mp3,.flac,.m4a,.mp4,.mov,.mkv,.avi,.aac,.webm",
        help="Comma-separated media extensions to include",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep extracted audio files when input is video",
    )
    parser.add_argument("--model-path", help="Path to trained meow classifier model")
    parser.add_argument("--model-threshold", type=float, default=0.75)
    parser.add_argument("--model-device", default="cpu")
    parser.add_argument(
        "--classify-only",
        action="store_true",
        help="Only classify each full file in _downloads and save by class, no segmentation",
    )
    parser.add_argument(
        "--fixed-duration",
        type=float,
        default=0.0,
        help="Split extracted audio into fixed-duration chunks in seconds (<=0 disables)",
    )
    parser.add_argument(
        "--dedup-downloads",
        action="store_true",
        help="Deduplicate files in _downloads by content hash",
    )
    parser.add_argument(
        "--prefilter-downloads",
        action="store_true",
        help="Classify full files in _downloads and move matched originals to _downloads1",
    )
    parser.add_argument(
        "--prefilter-window",
        type=float,
        default=5.0,
        help="Sliding window length in seconds for _downloads prefilter",
    )
    parser.add_argument(
        "--prefilter-min-hit-windows",
        type=int,
        default=1,
        help="Minimum matched windows required to keep a file in prefilter",
    )
    parser.add_argument(
        "--prefilter-hop",
        type=float,
        default=2.5,
        help="Sliding hop length in seconds for prefilter (smaller means more overlap)",
    )
    parser.add_argument(
        "--prefilter-negative-labels",
        default="non_meow,background,noise,silence,other,none,negative",
        help="Comma-separated labels treated as negative classes in prefilter",
    )
    parser.add_argument(
        "--prefilter-export-hits",
        action="store_true",
        help="Export matched windows as short wav clips for quick manual review",
    )
    parser.add_argument(
        "--prefilter-review-json",
        action="store_true",
        help="Write review manifest json with hit windows to _downloads1/review_manifest.json",
    )
    parser.add_argument(
        "--prefilter-min-avg-prob",
        type=float,
        default=0.0,
        help="Minimum average probability across hit windows (<=0 disables)",
    )
    parser.add_argument(
        "--prefilter-min-dominant-ratio",
        type=float,
        default=0.0,
        help="Minimum dominant-label ratio among hit windows (<=0 disables)",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    return Config(
        sample_rate=args.sample_rate,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        max_silence=args.max_silence,
        rms_threshold=args.rms_threshold,
        padding=args.padding,
    )


def is_video(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi"}


def extract_audio_from_video(video_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_path = output_dir / f"{video_path.stem}_audio.wav"
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(DEFAULT_CONFIG.sample_rate),
        str(audio_path),
    ]
    import subprocess

    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return audio_path


def download_with_ytdlp(url: str, download_dir: Path, index: int) -> Path:
    import yt_dlp

    download_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(download_dir / f"remote_{index:03d}.%(ext)s")
    ydl_opts = {
        "outtmpl": output_template,
        "format": "bestvideo*+bestaudio/best",
        "quiet": True,
        "noplaylist": True,
        "merge_output_format": "mp4",
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        candidates = sorted(download_dir.glob(f"remote_{index:03d}.*"))
        if candidates:
            return candidates[-1]
        filename = ydl.prepare_filename(info)
    return Path(filename)


def download_from_url(url: str, download_dir: Path, index: int, retries: int = 2) -> Path:
    import time
    import urllib.request

    if any(host in url for host in ("bilibili.com", "b23.tv", "douyin.com")):
        return download_with_ytdlp(url, download_dir, index)

    download_dir.mkdir(parents=True, exist_ok=True)
    filename = url.split("?")[0].split("/")[-1]
    if not filename:
        filename = f"downloaded_{index:03d}"
    output_path = download_dir / filename

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept": "*/*",
    }

    if "douyin.com" in url:
        headers["Referer"] = "https://www.douyin.com/"

    last_error = None
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=30) as response:
                output_path.write_bytes(response.read())
            return output_path
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue

    return download_with_ytdlp(url, download_dir, index)


def load_urls(path: Path) -> List[str]:
    if not path.exists():
        return []
    urls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        urls.append(line)
    return urls


def _file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    import hashlib

    sha = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            sha.update(chunk)
    return sha.hexdigest()


def dedup_downloads(input_dir: Path) -> dict:
    download_dir = input_dir / "_downloads"
    if not download_dir.exists():
        return {
            "input_dir": str(input_dir),
            "download_dir": str(download_dir),
            "total_files": 0,
            "removed_count": 0,
            "kept_count": 0,
            "removed": [],
            "warning": "_downloads not found",
        }

    files = sorted([p for p in download_dir.rglob("*") if p.is_file()])
    seen: dict[str, Path] = {}
    removed: List[dict] = []

    for path in files:
        digest = _file_sha256(path)
        if digest in seen:
            original = seen[digest]
            path.unlink(missing_ok=True)
            removed.append(
                {
                    "file": str(path),
                    "duplicate_of": str(original),
                    "sha256": digest,
                }
            )
        else:
            seen[digest] = path

    return {
        "input_dir": str(input_dir),
        "download_dir": str(download_dir),
        "total_files": len(files),
        "removed_count": len(removed),
        "kept_count": len(files) - len(removed),
        "removed": removed,
    }


def prefilter_downloads_by_model(
    input_dir: Path,
    config: Config,
    model_path: Path,
    threshold: float,
    device: str,
    extensions_csv: str,
    window_seconds: float,
    min_hit_windows: int,
    hop_seconds: float,
    negative_labels_csv: str,
    export_hits: bool,
    write_review_json: bool,
    min_avg_prob: float,
    min_dominant_ratio: float,
) -> dict:
    download_dir = input_dir / "_downloads"
    target_dir = input_dir / "_downloads1"

    if not download_dir.exists():
        return {
            "input_dir": str(input_dir),
            "download_dir": str(download_dir),
            "target_dir": str(target_dir),
            "total_files": 0,
            "matched_count": 0,
            "moved": [],
            "skipped": [],
            "warning": "_downloads not found",
        }

    extensions = {ext.strip().lower() for ext in extensions_csv.split(",") if ext.strip()}
    media_files = sorted([p for p in download_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions])

    classifier = MeowClassifier(model_path, TrainConfig(sample_rate=config.sample_rate, device=device))
    target_dir.mkdir(parents=True, exist_ok=True)
    review_clips_dir = target_dir / "_review_clips"
    if export_hits:
        review_clips_dir.mkdir(parents=True, exist_ok=True)

    moved: List[dict] = []
    skipped: List[dict] = []
    review_items: List[dict] = []

    window_seconds = max(0.1, float(window_seconds))
    hop_seconds = max(0.05, float(hop_seconds))
    min_hit_windows = max(1, int(min_hit_windows))
    min_avg_prob = max(0.0, float(min_avg_prob))
    min_dominant_ratio = max(0.0, float(min_dominant_ratio))
    negative_labels = {
        _normalize_label(x)
        for x in negative_labels_csv.split(",")
        if _normalize_label(x)
    }

    for file_path in media_files:
        work_audio_path = file_path
        temp_audio_path: Path | None = None

        try:
            if is_video(file_path):
                temp_audio_path = extract_audio_from_video(file_path, target_dir / "_audio_prefilter")
                work_audio_path = temp_audio_path

            audio, sr = load_audio(work_audio_path, config.sample_rate)
            window_samples = int(window_seconds * sr)
            if window_samples <= 0:
                window_samples = int(5.0 * sr)
            hop_samples = int(hop_seconds * sr)
            if hop_samples <= 0:
                hop_samples = max(1, window_samples // 2)

            hit_windows: List[dict] = []
            best_pred: dict | None = None
            best_prob = -1.0

            start_positions = [0] if len(audio) <= window_samples else list(range(0, max(1, len(audio) - window_samples + 1), hop_samples))
            if start_positions:
                last_start = max(0, len(audio) - window_samples)
                if start_positions[-1] != last_start:
                    start_positions.append(last_start)

            for start in start_positions:
                end = min(len(audio), start + window_samples)
                chunk = audio[start:end]
                if len(chunk) == 0:
                    continue

                pred = classifier.predict(chunk)
                pred_label = str(pred["pred_label"])
                pred_prob = float(pred["pred_prob"])

                if pred_prob > best_prob:
                    best_prob = pred_prob
                    best_pred = {
                        "pred_label": pred_label,
                        "pred_prob": pred_prob,
                        "window_start": start / sr,
                        "window_end": end / sr,
                    }

                if (not _is_negative_label(pred_label, negative_labels)) and pred_prob >= threshold:
                    hit_windows.append(
                        {
                            "pred_label": pred_label,
                            "pred_prob": pred_prob,
                            "start": start / sr,
                            "end": end / sr,
                        }
                    )

            dominant_label = None
            dominant_ratio = 0.0
            avg_hit_prob = 0.0
            if hit_windows:
                label_counts: dict[str, int] = {}
                prob_sum = 0.0
                for w in hit_windows:
                    lb = str(w["pred_label"])
                    label_counts[lb] = label_counts.get(lb, 0) + 1
                    prob_sum += float(w["pred_prob"])
                dominant_label, dominant_count = max(label_counts.items(), key=lambda x: x[1])
                dominant_ratio = dominant_count / len(hit_windows)
                avg_hit_prob = prob_sum / len(hit_windows)

            passed = len(hit_windows) >= min_hit_windows
            if passed and min_avg_prob > 0:
                passed = avg_hit_prob >= min_avg_prob
            if passed and min_dominant_ratio > 0:
                passed = dominant_ratio >= min_dominant_ratio

            if passed:
                rel_path = file_path.relative_to(download_dir)
                dest_path = target_dir / rel_path
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(file_path), str(dest_path))

                exported_hit_clips: List[str] = []
                if export_hits:
                    try:
                        moved_audio_path = dest_path
                        temp_for_export: Path | None = None
                        if is_video(dest_path):
                            temp_for_export = extract_audio_from_video(dest_path, target_dir / "_audio_prefilter")
                            moved_audio_path = temp_for_export
                        moved_audio, moved_sr = load_audio(moved_audio_path, config.sample_rate)

                        base_tag = _sanitize_label_for_dir(dest_path.stem)
                        for idx, w in enumerate(hit_windows, start=1):
                            s = max(0, int(float(w["start"]) * moved_sr))
                            e = min(len(moved_audio), int(float(w["end"]) * moved_sr))
                            if e <= s:
                                continue
                            clip = moved_audio[s:e]
                            clip_name = f"{base_tag}.hit_{idx:03d}.{int(float(w['start']))}_{int(float(w['end']))}.wav"
                            clip_path = review_clips_dir / clip_name
                            sf.write(clip_path, clip, moved_sr)
                            exported_hit_clips.append(str(clip_path))

                        if temp_for_export is not None:
                            temp_for_export.unlink(missing_ok=True)
                    except Exception:
                        pass

                item = {
                    "source": str(file_path),
                    "target": str(dest_path),
                    "hit_window_count": len(hit_windows),
                    "hit_windows": hit_windows,
                    "dominant_label": dominant_label,
                    "dominant_ratio": dominant_ratio,
                    "avg_hit_prob": avg_hit_prob,
                    "action": "moved",
                    "review_hit_clips": exported_hit_clips,
                }
                moved.append(item)
                review_items.append(item)
            else:
                skipped_item = {
                    "source": str(file_path),
                    "reason": "insufficient_hits_or_low_consistency",
                    "hit_window_count": len(hit_windows),
                    "dominant_label": dominant_label,
                    "dominant_ratio": dominant_ratio,
                    "avg_hit_prob": avg_hit_prob,
                    "best_pred": best_pred,
                }
                skipped.append(skipped_item)
                review_items.append(skipped_item)
        except Exception as exc:
            skipped.append(
                {
                    "source": str(file_path),
                    "reason": "error",
                    "error": str(exc),
                }
            )
        finally:
            if temp_audio_path is not None:
                temp_audio_path.unlink(missing_ok=True)

    temp_audio_dir = target_dir / "_audio_prefilter"
    if temp_audio_dir.exists() and not any(temp_audio_dir.iterdir()):
        temp_audio_dir.rmdir()

    review_manifest_path = target_dir / "review_manifest.json"
    if write_review_json:
        review_manifest = {
            "input_dir": str(input_dir),
            "download_dir": str(download_dir),
            "target_dir": str(target_dir),
            "total_files": len(media_files),
            "matched_count": len(moved),
            "window_seconds": window_seconds,
            "hop_seconds": hop_seconds,
            "min_hit_windows": min_hit_windows,
            "min_avg_prob": min_avg_prob,
            "min_dominant_ratio": min_dominant_ratio,
            "negative_labels": sorted(negative_labels),
            "items": review_items,
        }
        review_manifest_path.write_text(json.dumps(review_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "input_dir": str(input_dir),
        "download_dir": str(download_dir),
        "target_dir": str(target_dir),
        "total_files": len(media_files),
        "matched_count": len(moved),
        "moved": moved,
        "skipped": skipped,
        "window_seconds": window_seconds,
        "hop_seconds": hop_seconds,
        "min_hit_windows": min_hit_windows,
        "min_avg_prob": min_avg_prob,
        "min_dominant_ratio": min_dominant_ratio,
        "negative_labels": sorted(negative_labels),
        "review_manifest": str(review_manifest_path) if write_review_json else None,
    }


def collect_inputs(args: argparse.Namespace) -> List[Path]:
    if args.download_only:
        if not args.input_dir:
            raise SystemExit("--download-only requires --input-dir")
        input_dir = Path(args.input_dir)
        url_file = input_dir / "media_urls.txt"
        urls = load_urls(url_file)
        if not urls:
            print(json.dumps({"warning": "no urls found"}, ensure_ascii=False))
            return []
        download_dir = input_dir / "_downloads"
        for idx, url in enumerate(urls, start=1):
            try:
                downloaded = download_from_url(url, download_dir, idx)
                print(json.dumps({"url": url, "file": str(downloaded)}, ensure_ascii=False))
            except Exception as exc:
                print(json.dumps({"url": url, "error": str(exc)}, ensure_ascii=False))
        return []

    if args.process_only or args.classify_only:
        mode_name = "--process-only" if args.process_only else "--classify-only"
        if not args.input_dir:
            raise SystemExit(f"{mode_name} requires --input-dir")
        input_dir = Path(args.input_dir)
        extensions = {ext.strip().lower() for ext in args.extensions.split(",") if ext.strip()}
        download_dir = input_dir / "_downloads"
        inputs = [p for p in download_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions]
        return sorted(inputs)

    if args.input_dir:
        input_dir = Path(args.input_dir)
        extensions = {ext.strip().lower() for ext in args.extensions.split(",") if ext.strip()}
        inputs = [p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions]

        url_file = input_dir / "media_urls.txt"
        urls = load_urls(url_file)
        if urls:
            download_dir = input_dir / "_downloads"
            for idx, url in enumerate(urls, start=1):
                try:
                    downloaded = download_from_url(url, download_dir, idx)
                    if downloaded.exists() and downloaded.suffix.lower() in extensions:
                        inputs.append(downloaded)
                    else:
                        print(
                            json.dumps(
                                {
                                    "url": url,
                                    "warning": "downloaded file extension not supported",
                                    "file": str(downloaded),
                                },
                                ensure_ascii=False,
                            )
                        )
                except Exception as exc:
                    print(json.dumps({"url": url, "error": str(exc)}, ensure_ascii=False))

        return sorted(inputs)
    if args.input:
        return [Path(args.input)]
    if args.input_url:
        download_dir = Path(args.output_dir) / "_downloads"
        downloaded = download_from_url(args.input_url, download_dir, 1)
        return [downloaded]
    raise SystemExit("Please provide --input-dir or an input file path.")


def _sanitize_label_for_dir(label: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in label).strip("_") or "unknown"


def _normalize_label(label: str) -> str:
    return "".join(ch.lower() for ch in str(label) if ch.isalnum() or ch in {"_", "-"}).strip()


def _is_negative_label(label: str, negative_labels: set[str]) -> bool:
    norm = _normalize_label(label)
    if norm in negative_labels:
        return True
    return norm.startswith("non_") or norm.startswith("non-") or norm.startswith("non")


def classify_segments_with_model(
    audio: np.ndarray,
    segments: List[Segment],
    sample_rate: int,
    model_path: Path,
    threshold: float,
    device: str,
) -> List[dict]:
    classifier = MeowClassifier(model_path, TrainConfig(sample_rate=sample_rate, device=device))
    labeled_segments: List[dict] = []

    for segment in segments:
        start_sample = int(segment.start * sample_rate)
        end_sample = int(segment.end * sample_rate)
        segment_audio = audio[start_sample:end_sample]
        if len(segment_audio) == 0:
            continue

        pred = classifier.predict(segment_audio)
        pred_prob = float(pred["pred_prob"])
        if pred_prob < threshold:
            continue

        labeled_segments.append(
            {
                "start": segment.start,
                "end": segment.end,
                "rms": segment.rms,
                "pred_label": str(pred["pred_label"]),
                "pred_prob": pred_prob,
                "pred_idx": int(pred["pred_idx"]),
                "top_k": pred["top_k"],
            }
        )

    return labeled_segments


def save_labeled_segments_by_class(
    audio: np.ndarray,
    labeled_segments: List[dict],
    output_dir: Path,
    base_name: str,
    sample_rate: int,
) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: List[Path] = []
    class_counts: dict[str, int] = {}

    for seg in labeled_segments:
        label = str(seg["pred_label"])
        safe_label = _sanitize_label_for_dir(label)
        class_dir = output_dir / safe_label
        class_dir.mkdir(parents=True, exist_ok=True)

        class_counts[safe_label] = class_counts.get(safe_label, 0) + 1
        idx = class_counts[safe_label]

        start_sample = int(float(seg["start"]) * sample_rate)
        end_sample = int(float(seg["end"]) * sample_rate)
        segment_audio = audio[start_sample:end_sample]

        output_path = class_dir / f"{base_name}.{idx:03d}.wav"
        sf.write(output_path, segment_audio, sample_rate)
        output_paths.append(output_path)

    return output_paths


def classify_full_audio_with_model(
    audio: np.ndarray,
    sample_rate: int,
    model_path: Path,
    threshold: float,
    device: str,
) -> dict | None:
    classifier = MeowClassifier(model_path, TrainConfig(sample_rate=sample_rate, device=device))
    pred = classifier.predict(audio)
    pred_prob = float(pred["pred_prob"])
    if pred_prob < threshold:
        return None

    return {
        "start": 0.0,
        "end": len(audio) / sample_rate,
        "rms": float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0,
        "pred_label": str(pred["pred_label"]),
        "pred_prob": pred_prob,
        "pred_idx": int(pred["pred_idx"]),
        "top_k": pred["top_k"],
    }


def save_classified_full_audio(
    audio: np.ndarray,
    classified: dict,
    output_dir: Path,
    base_name: str,
    sample_rate: int,
) -> Path:
    label = str(classified["pred_label"])
    safe_label = _sanitize_label_for_dir(label)
    class_dir = output_dir / safe_label
    class_dir.mkdir(parents=True, exist_ok=True)
    output_path = class_dir / f"{base_name}.wav"
    sf.write(output_path, audio, sample_rate)
    return output_path


def run_single(
    input_path: Path,
    config: Config,
    output_dir: Path | None,
    keep_audio: bool,
    model_path: Path | None,
    threshold: float,
    device: str,
    classify_only: bool,
    fixed_duration: float,
) -> dict:
    audio_path = input_path
    temp_audio_dir = None
    if is_video(input_path):
        temp_audio_dir = (output_dir or Path("outputs")) / "_audio"
        audio_path = extract_audio_from_video(input_path, temp_audio_dir)

    audio, sr = load_audio(audio_path, config.sample_rate)

    if classify_only:
        if model_path is None:
            raise SystemExit("--classify-only requires --model-path")

        classified = classify_full_audio_with_model(
            audio,
            sr,
            model_path,
            threshold,
            device,
        )

        output_paths: List[Path] = []
        classified_items: List[dict] = []
        if classified is not None:
            classified_items.append(classified)
            if output_dir is not None:
                output_paths = [save_classified_full_audio(audio, classified, output_dir, audio_path.stem, sr)]

        result = {
            "file": str(audio_path),
            "sample_rate": sr,
            "segment_count": len(classified_items),
            "segments": classified_items,
            "output_files": [str(p) for p in output_paths],
        }
    else:
        if fixed_duration > 0:
            split = build_fixed_intervals(audio, sr, fixed_duration)
            segments = extract_segments(audio, split, sr, 0.0, 0.0)
        else:
            intervals = detect_non_silent_intervals(
                audio,
                sr,
                config.rms_threshold,
                config.min_duration,
                config.max_silence,
            )
            padding_samples = int(config.padding * sr)
            merged = merge_intervals(intervals, padding_samples)
            split = split_intervals(merged, sr, config.max_duration)
            segments = extract_segments(audio, split, sr, config.padding, config.min_duration)

        labeled_segments: List[dict] = []
        if model_path is not None:
            labeled_segments = classify_segments_with_model(
                audio,
                segments,
                sr,
                model_path,
                threshold,
                device,
            )

        output_paths = []
        if output_dir is not None:
            if model_path is not None:
                output_paths = save_labeled_segments_by_class(
                    audio,
                    labeled_segments,
                    output_dir,
                    audio_path.stem,
                    sr,
                )
            else:
                output_paths = save_segments(audio, segments, output_dir, audio_path.stem, sr)

        result = {
            "file": str(audio_path),
            "sample_rate": sr,
            "segment_count": len(labeled_segments) if model_path is not None else len(segments),
            "segments": labeled_segments if model_path is not None else [segment.__dict__ for segment in segments],
            "output_files": [str(p) for p in output_paths],
        }
    result["source"] = str(input_path)

    if temp_audio_dir and not keep_audio:
        audio_path.unlink(missing_ok=True)

    return result


def main() -> None:
    args = parse_args()

    if args.dedup_downloads:
        if not args.input_dir:
            raise SystemExit("--dedup-downloads requires --input-dir")
        summary = dedup_downloads(Path(args.input_dir))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    config = build_config(args)

    if args.prefilter_downloads:
        if not args.input_dir:
            raise SystemExit("--prefilter-downloads requires --input-dir")
        if not args.model_path:
            raise SystemExit("--prefilter-downloads requires --model-path")

        summary = prefilter_downloads_by_model(
            input_dir=Path(args.input_dir),
            config=config,
            model_path=Path(args.model_path),
            threshold=args.model_threshold,
            device=args.model_device,
            extensions_csv=args.extensions,
            window_seconds=args.prefilter_window,
            min_hit_windows=args.prefilter_min_hit_windows,
            hop_seconds=args.prefilter_hop,
            negative_labels_csv=args.prefilter_negative_labels,
            export_hits=args.prefilter_export_hits,
            write_review_json=args.prefilter_review_json,
            min_avg_prob=args.prefilter_min_avg_prob,
            min_dominant_ratio=args.prefilter_min_dominant_ratio,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    output_dir = None if args.no_save else Path(args.output_dir)
    inputs = collect_inputs(args)

    results = []
    for path in inputs:
        try:
            result = run_single(
                path,
                config,
                output_dir,
                args.keep_audio,
                Path(args.model_path) if args.model_path else None,
                args.model_threshold,
                args.model_device,
                args.classify_only,
                args.fixed_duration,
            )
            results.append(result)
        except Exception as exc:
            results.append(
                {
                    "source": str(path),
                    "error": str(exc),
                }
            )

    print(json.dumps({"count": len(results), "items": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
