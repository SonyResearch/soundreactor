"""Exercise embedded MP4 audio decoding with real FFmpeg and no model weights."""
import importlib.util
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("preprocess_media_release", ROOT / "scripts/preprocess.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


def ffmpeg(*args):
    return subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", *map(str, args)],
                          check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe are required for the media integration tests")
    root = tmp_path_factory.mktemp("embedded_audio")
    tones = root / "tones.mp4"
    # Mark the second, stereo track as default so implicit FFmpeg stream
    # selection would disagree with the first track inspected by ffprobe.
    ffmpeg("-f", "lavfi", "-i", "color=c=black:s=32x32:r=30:d=1",
           "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
           "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=1",
           "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0",
           "-c:v", "mpeg4", "-q:v", "5", "-c:a", "aac", "-ac:a:0", "1", "-ac:a:1", "2",
           "-disposition:a:0", "0", "-disposition:a:1", "default", "-threads", "2", "-t", "1", tones)
    no_audio = root / "no_audio.mp4"
    ffmpeg("-i", tones, "-map", "0:v:0", "-c:v", "copy", "-an", no_audio)
    silent_audio = root / "silent_audio.mp4"
    ffmpeg("-i", no_audio, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-t", "1", silent_audio)
    return tones, no_audio, silent_audio


@pytest.fixture(scope="module")
def first_track_reference(media):
    video, _, _ = media
    # Decode once from the beginning without seeking, then select samples in
    # NumPy. This independent crop detects timestamp/priming misalignment.
    raw = ffmpeg("-i", video, "-map", "0:a:0", "-vn", "-t", "1",
                 "-ar", release.SAMPLE_RATE, "-ac", "2", "-f", "f32le", "pipe:1")
    reference = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T
    assert reference.shape == (2, release.SAMPLE_RATE)
    return reference


def dominant_frequency(waveform):
    spectrum = np.abs(np.fft.rfft(waveform))
    return np.fft.rfftfreq(len(waveform), 1 / release.SAMPLE_RATE)[np.argmax(spectrum)]


@pytest.mark.parametrize("dataset", ["ogame", "vggsound"])
@pytest.mark.parametrize("start", [0, 0.2])
def test_embedded_audio_uses_first_track_and_aligned_interval(media, first_track_reference, tmp_path, dataset, start):
    video, _, _ = media
    csv = tmp_path / "input.csv"
    csv.write_text(f"id,video_path\nclip,{video}\n")
    source = release.read_sources(csv, dataset)[0]
    assert source["audio"] == source["video"] == str(video)
    timeline = release.source_timeline(source["video"], source["audio"])
    assert all(stream["start_seconds"] == 0 for stream in timeline.values())
    frames, samples = 12, 19200
    pixels, _ = release.decode_video(video, dict(width=32, height=32), start, frames)
    waveform, _ = release.decode_audio(source["audio"], start, samples)
    assert pixels.shape == (frames, 3, 32, 32)
    assert waveform.shape == (2, samples) and np.isfinite(waveform).all()
    assert np.sqrt(np.mean(waveform ** 2)) > 0.01
    assert abs(dominant_frequency(waveform[0]) - 440) < 3
    first_sample = round(start * release.SAMPLE_RATE)
    expected = first_track_reference[:, first_sample:first_sample + samples]
    np.testing.assert_allclose(waveform, expected, rtol=1e-6, atol=1e-7)
    # Check the fixture actually exposes the wrong-track case, not just two
    # interchangeable streams. Default automatic selection is the 880 Hz track.
    auto = np.frombuffer(ffmpeg("-i", video, "-ss", start, "-vn", "-t", samples / release.SAMPLE_RATE,
                               "-ar", release.SAMPLE_RATE, "-ac", "2", "-f", "f32le", "pipe:1"),
                         dtype=np.float32).reshape(-1, 2)
    assert abs(dominant_frequency(auto[:, 0]) - 880) < 3


def test_video_without_audio_reports_csv_audio_path(media):
    _, video, _ = media
    with pytest.raises(ValueError, match="has no audio stream.*audio_path"):
        release.source_timeline(video, video)


def test_silent_audio_track_is_valid_and_short_audio_is_not_padded(media):
    _, _, video = media
    release.source_timeline(video, video)
    waveform, _ = release.decode_audio(video, 0, 24000)
    assert waveform.shape == (2, 24000) and np.isfinite(waveform).all()
    assert np.max(np.abs(waveform)) < 1e-6
    with pytest.raises(ValueError, match="padding is not permitted"):
        release.decode_audio(video, 0, 96000)
