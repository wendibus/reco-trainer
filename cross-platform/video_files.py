"""Videos on disk: finding them, reading length and size, and extracting images (ffmpeg or the Apple extractor).

Standard library only. Must never import local_worker,
which runs as a script (__main__).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from worker_base import run_extraction_command
from worker_state import localized


BASE_DIR = Path(__file__).resolve().parent

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v"}


def discover_videos(folder: Path) -> list[Path]:
    return sorted(
        (path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS and ".reco-training" not in path.parts),
        key=lambda path: str(path).casefold(),
    )


def media_info(path: Path, apple_extractor: Path | None = None) -> tuple[float, int, int]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        if apple_extractor is None:
            raise RuntimeError(localized("Video-Metadaten können lokal nicht gelesen werden.", "Video metadata could not be read locally.", "No se pudieron leer los metadatos del vídeo localmente.", "Les métadonnées vidéo n’ont pas pu être lues localement."))
        result = subprocess.run([str(apple_extractor), "--probe", str(path)], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(localized(f"Video konnte nicht gelesen werden: {path.name}", f"Video could not be read: {path.name}", f"No se pudo leer el vídeo: {path.name}", f"La vidéo n’a pas pu être lue : {path.name}") + f"\n{result.stderr.strip()}")
        payload = json.loads(result.stdout)
        return float(payload["duration"]), int(payload["width"]), int(payload["height"])
    command = [
        ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height:format=duration",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(localized(f"Video konnte nicht gelesen werden: {path.name}", f"Video could not be read: {path.name}", f"No se pudo leer el vídeo: {path.name}", f"La vidéo n’a pas pu être lue : {path.name}") + f"\n{result.stderr.strip()}")
    payload = json.loads(result.stdout)
    streams = payload.get("streams") or []
    duration = float((payload.get("format") or {}).get("duration") or 0)
    if not streams or duration <= 0:
        raise RuntimeError(localized(f"Video enthält keine lesbare Bildspur: {path.name}", f"Video has no readable video track: {path.name}", f"El vídeo no tiene una pista de vídeo legible: {path.name}", f"La vidéo ne contient aucune piste vidéo lisible : {path.name}"))
    return duration, int(streams[0].get("width") or 0), int(streams[0].get("height") or 0)


def native_frame_extractor(root: Path) -> Path:
    # The Mac app ships this extractor precompiled (no Xcode tools needed on the user's Mac).
    bundled = os.environ.get("RECO_FRAME_EXTRACTOR")
    if bundled and Path(bundled).is_file() and os.access(bundled, os.X_OK):
        return Path(bundled)
    source = BASE_DIR / "frame_extractor.swift"
    if sys.platform != "darwin" or not source.is_file():
        raise RuntimeError(localized("FFmpeg wurde nicht gefunden.", "FFmpeg was not found.", "No se encontró FFmpeg.", "FFmpeg est introuvable."))
    compiler = shutil.which("swiftc") or "/usr/bin/swiftc"
    if not Path(compiler).exists():
        raise RuntimeError(localized("Weder FFmpeg noch die Xcode Command Line Tools wurden gefunden.", "Neither FFmpeg nor the Xcode Command Line Tools were found.", "No se encontraron ni FFmpeg ni las Herramientas de línea de comandos de Xcode.", "Ni FFmpeg ni les outils en ligne de commande Xcode n’ont été trouvés."))
    binary = root / ".runtime" / "bin" / "reco-frame-extractor"
    binary.parent.mkdir(parents=True, exist_ok=True)
    if not binary.is_file() or binary.stat().st_mtime < source.stat().st_mtime:
        module_cache = root / ".runtime" / "swift-module-cache"
        module_cache.mkdir(parents=True, exist_ok=True)
        result = subprocess.run([compiler, "-module-cache-path", str(module_cache), str(source), "-o", str(binary)], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(localized("Lokaler Apple-Frame-Extraktor konnte nicht erstellt werden.", "The local Apple frame extractor could not be built.", "No se pudo compilar el extractor de fotogramas local de Apple.", "L’extracteur d’images Apple local n’a pas pu être compilé.") + f"\n{result.stderr.strip()}")
    return binary


def extract_frames_for_video(
    video: Path,
    duration: float,
    width: int,
    height: int,
    target_count: int,
    output_dir: Path,
    prefix: str,
    ffmpeg: str | None,
    apple_extractor: Path | None,
    failure_message: str,
    on_frames: Callable[[int], None] | None = None,
    section: tuple[float, float, float] | None = None,
) -> tuple[list[Path], float, int, int]:
    """Extract up to target_count evenly spaced frames from one video.

    With section=(start, length, rate) it instead takes target_count frames at a fixed rate
    (frames per second) from start to start + length seconds, as the tracking simulation needs.

    Shared by initial project preparation and active-learning dataset expansion,
    which previously built the same ffmpeg/Apple-extractor command and the same
    even-height output scaling twice with only cosmetic differences.

    Returns the generated frame paths (sorted), the sampling rate actually used
    (frames per second of source video, needed by callers to compute each
    frame's timestamp), and the output width/height. Frames keep the video's
    native resolution (no downscaling): small objects such as players in the far
    corner of a full-field panorama need every pixel.
    """
    pattern = output_dir / f"{prefix}-%06d.jpg"
    if section:
        start, length, rate = section
        end = start + length
        command = (
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(video),
             "-vf", f"fps={rate:.8f}",
             "-frames:v", str(target_count), "-q:v", "2", str(pattern)]
            if ffmpeg else
            [str(apple_extractor), str(video), str(output_dir), prefix, str(target_count), f"{start:.3f}", f"{1 / rate:.6f}"]
        )
    else:
        start, end = 0.0, duration
        rate = max(target_count / duration, 1 / max(duration, 1.0))
        command = (
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
             "-vf", f"fps={rate:.8f}",
             "-frames:v", str(target_count), "-q:v", "2", str(pattern)]
            if ffmpeg else
            [str(apple_extractor), str(video), str(output_dir), prefix, str(target_count)]
        )
    # Frames more than two seconds apart: seek to each one instead of decoding the whole stretch
    # through an fps filter. For a long 4K HEVC video that meant decoding every frame on the CPU to
    # keep a few dozen of them. Dense sections (tracking simulation) still decode in one go.
    seek_each = bool(ffmpeg) and 1 / rate >= 2.0
    # Both extractors write the frames one by one, so counting them gives the progress.
    tick = (lambda: on_frames(sum(1 for _ in output_dir.glob(f"{prefix}-*.jpg")))) if on_frames else None
    if seek_each:
        # Same timestamps as the fps filter gave: frame i (from 1) at start + (i - 1) / rate.
        returncode, stderr = 0, ""
        for index in range(target_count):
            at = start + index / rate
            if at >= min(end, duration):
                break
            frame_command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{at:.3f}", "-i", str(video),
                             "-frames:v", "1", "-q:v", "2", str(output_dir / f"{prefix}-{index + 1:06d}.jpg")]
            returncode, stderr = run_extraction_command(frame_command, tick)
            if returncode != 0:
                break
            if tick:
                tick()
    else:
        returncode, stderr = run_extraction_command(command, tick)
    if returncode != 0:
        raise RuntimeError(f"{failure_message}: {video.name}\n{stderr.strip()}")
    generated = sorted(output_dir.glob(f"{prefix}-*.jpg"))
    return generated, rate, max(1, width), max(1, height)
