"""Decode and annotate gameplay at the historical 5 Hz cadence."""

import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryFile

from PIL import Image, ImageDraw, ImageFont

from .model import CLASSES

FPS = 5
SIZE = (960, 540)


def frames(video, ffmpeg="ffmpeg"):
    command = [str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "2",
               "-i", str(video), "-map", "0:v:0", "-an", "-filter_threads", "2",
               "-vf", "setpts=PTS-STARTPTS,fps=5:round=up:start_time=0", "-c:v", "ppm",
               "-threads", "2", "-f", "image2pipe", "pipe:1"]
    with TemporaryFile() as errors, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as decoder:
        try:
            while (magic := decoder.stdout.readline()):
                if magic != b"P6\n":
                    raise ValueError("Expected an RGB PPM frame from FFmpeg")
                width, height = map(int, decoder.stdout.readline().split())
                if decoder.stdout.readline().strip() != b"255":
                    raise ValueError("Expected 8-bit RGB")
                pixels = decoder.stdout.read(width * height * 3)
                if len(pixels) != width * height * 3:
                    raise ValueError("Truncated FFmpeg frame")
                yield Image.frombytes("RGB", (width, height), pixels)
            if decoder.wait():
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors="replace"))
        finally:
            if decoder.poll() is None:
                decoder.kill()


def overlay(image, time, result):
    canvas = Image.new("RGB", SIZE, "#152332")
    frame = image.copy()
    frame.thumbnail((960, 450))
    canvas.paste(frame, ((SIZE[0] - frame.width)//2, (450 - frame.height)//2))
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 460), f"{time:6.1f}s   D3 / P1: {result['label']}", fill="white", font=ImageFont.load_default(size=25))
    values = "   ".join(f"{name} {result['probabilities'][name]:.1%}" for name in CLASSES)
    draw.text((18, 499), values, fill="#b4d4eb", font=ImageFont.load_default(size=18))
    return canvas


def predict_video(model, video, *, source, geometry="auto", csv_path, annotated=None, ffmpeg="ffmpeg"):
    input_path = Path(video).resolve(strict=True)
    outputs = [Path(csv_path).resolve()]
    if annotated is not None:
        outputs.append(Path(annotated).resolve())
    if len(set([input_path, *outputs])) != len(outputs)+1:
        raise ValueError("Input, CSV and annotated MP4 must have distinct paths")
    count = 0
    with outputs[0].open("w", newline="", encoding="utf-8") as out, TemporaryFile() as errors:
        writer = csv.writer(out)
        writer.writerow(("timestamp_s", "prediction", *CLASSES))
        encoder = None
        if annotated is not None:
            args = [str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS),
                    "-i", "-", "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(outputs[1])]
            encoder = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=errors)
        try:
            for count, image in enumerate(frames(input_path, ffmpeg), start=1):
                time = (count - 1) / FPS
                prediction = model.predict(image, source=source, geometry=geometry)
                writer.writerow((f"{time:.1f}", prediction["label"], *prediction["probabilities"].values()))
                if encoder is not None:
                    encoder.stdin.write(overlay(image, time, prediction).tobytes())
            if encoder is not None:
                encoder.stdin.close()
                if encoder.wait():
                    errors.seek(0)
                    raise RuntimeError(errors.read().decode(errors="replace"))
        finally:
            if encoder is not None and encoder.poll() is None:
                encoder.kill()
                encoder.wait()
    if count == 0:
        raise ValueError("No video frames found")
    return count
