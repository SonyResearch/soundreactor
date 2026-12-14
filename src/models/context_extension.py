"""Duration-based settings for the interleaved streaming transformer."""

import math


def context_extension_settings(
    mode, *, num_frames, frame_rate=30.0, original_duration=8.0,
    tokens_per_frame=2,
):
    """Resolve a requested extension against the model's original duration.

    SoundReactor consumes two AR positions per generated audio segment: an
    audio/BOS position followed by a video position.  Using durations here
    avoids accidentally dividing the number of frames by that doubled count.
    ``none`` keeps the original RoPE frequencies while allowing extrapolation;
    ``swa``/``sliding`` retains only the most recent original-duration window.
    """
    canonical_mode = str(mode).lower()
    if canonical_mode == "swa":
        canonical_mode = "sliding"
    if canonical_mode not in {"none", "sliding", "pi", "ntk"}:
        raise ValueError(f"Unknown context extension mode: {mode!r}")
    if isinstance(num_frames, bool) or int(num_frames) != num_frames or num_frames <= 0:
        raise ValueError("num_frames must be a positive integer")
    if not math.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError("frame_rate must be finite and positive")
    if not math.isfinite(original_duration) or original_duration <= 0:
        raise ValueError("original_duration must be finite and positive")
    if (isinstance(tokens_per_frame, bool) or int(tokens_per_frame) != tokens_per_frame
            or tokens_per_frame <= 0):
        raise ValueError("tokens_per_frame must be a positive integer")

    generated_duration = int(num_frames) / float(frame_rate)
    factor = (max(1.0, generated_duration / float(original_duration))
              if canonical_mode in {"pi", "ntk"} else 1.0)
    original_frames = round(float(original_duration) * float(frame_rate))
    if original_frames < 1:
        raise ValueError("original_duration must contain at least one frame")
    window_size = (original_frames * int(tokens_per_frame)
                   if canonical_mode == "sliding" else None)
    return {
        "mode": canonical_mode,
        "factor": factor,
        "window_size": window_size,
        "generated_duration": generated_duration,
        "original_duration": float(original_duration),
        "frame_rate": float(frame_rate),
        "tokens_per_frame": int(tokens_per_frame),
    }


def configure_context_extension(transformer, mode, **kwargs):
    """Apply duration-based settings before ``transformer.setup_caches``."""
    settings = context_extension_settings(mode, **kwargs)
    transformer.set_context_extension(
        settings["mode"], factor=settings["factor"], window_size=settings["window_size"]
    )
    return settings
