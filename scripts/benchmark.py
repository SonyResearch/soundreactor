#!/usr/bin/env python3
"""Benchmark the released streaming pipeline, including the first audio segment.

The E2E and breakdown modes run separately. E2E synchronizes after each emitted
audio segment; breakdown adds synchronization around each stage and therefore
has its own end-to-end numbers. Model loading, decoding the input video, and
writing output files are outside the model timer. Input decoding is reported
separately, including a decode-plus-inference total for each repetition.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from runtime import (FPS, PROFILES, SR, count_head_calls, dump, load_assets,
                     load_runtime, positive_int, reset_seed, resolve_context_mode)

STAGES = ("before_ar", "ar", "diffusion", "vae")


def positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive duration")
    return number


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--dataset", choices=PROFILES, required=True)
    source = result.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Original input video; decoded once before timing")
    source.add_argument("--manifest", type=Path, help="Input manifest containing original video source paths")
    result.add_argument("--sample-id", help="Required with --manifest")
    result.add_argument("--duration", type=positive_seconds, default=8., help="Seconds, rounded to the nearest 30 FPS frame (default: 8)")
    result.add_argument("--start-seconds", type=float, help="Start offset; defaults to 0 or the manifest's offset")
    result.add_argument("--nfe", type=int, nargs="+", choices=(1, 2, 4), default=[4],
                        help="Head evaluations per audio latent (default: 4); accepts multiple values")
    result.add_argument("--context-mode", choices=("none", "swa", "pi", "ntk"),
                        help="Default: ntk above 8 seconds of effective duration, none otherwise. "
                             "PI/NTK factor = max(1, effective_duration / 8); SWA uses an 8-second window")
    result.add_argument("--mode", choices=("e2e", "breakdown", "both"), default="both")
    result.add_argument("--decoder-cuda-graph", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable streaming VAE CUDA graphs (default); --no-decoder-cuda-graph uses eager decoding")
    result.add_argument("--warmup", type=positive_int, default=1, help="Full-clip warmups per mode/NFE, always >= 1")
    result.add_argument("--repeats", type=positive_int, default=3)
    result.add_argument("--gpu", type=int, default=0, help="nvidia-smi index visible in this environment (default: 0)")
    result.add_argument("--seed", type=int, default=5031)
    result.add_argument("--assets", type=Path, required=True, help="Explicit JSON asset paths: flat path keys or a dataset-keyed object")
    result.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    result.add_argument("--save-audio", action="store_true", help="Save unnormalized float WAV and latent tensors for the first repeat of each mode/NFE")
    return result


def resolve_input(args):
    """Resolve original media, never silently reuse or pad an 8-second cache."""
    frames = int(math.floor(args.duration * FPS + .5))
    if frames < 1:
        raise ValueError(f"Duration must produce at least one frame at {FPS} FPS")
    sample = None
    if args.manifest:
        if not args.sample_id:
            raise ValueError("--sample-id is required with --manifest")
        manifest = json.loads(args.manifest.read_text())
        samples = [s for s in manifest["samples"] if s["id"] == args.sample_id and s["dataset"] == args.dataset]
        if len(samples) != 1:
            raise ValueError("--sample-id must select exactly one sample in the requested dataset")
        sample = samples[0]
        video = Path(sample["source"])
        if not video.is_absolute():
            video = args.manifest.parent / video
        default_start = float(sample.get("start_seconds", 0))
    else:
        if args.sample_id:
            raise ValueError("--sample-id requires --manifest")
        video, default_start = args.video, 0.
    start = default_start if args.start_seconds is None else args.start_seconds
    if not math.isfinite(start) or start < 0:
        raise ValueError("--start-seconds must be finite and nonnegative")
    if not video.is_file():
        raise FileNotFoundError(f"Input video not found: {video}")
    return dict(source=str(video.resolve()), sample_id=sample["id"] if sample else video.stem,
                manifest=str(args.manifest.resolve()) if args.manifest else None,
                start_seconds=start, requested_duration_seconds=args.duration,
                duration_seconds=frames / FPS, frames=frames, fps=FPS,
                sample_rate=SR, width=PROFILES[args.dataset]["input"]["width"], height=PROFILES[args.dataset]["input"]["height"])


def decode_input(info, *, measure_latency=True):
    import numpy as np
    started = time.perf_counter() if measure_latency else None
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-ss", str(info["start_seconds"]),
               "-i", info["source"], "-an", "-sn", "-vf",
               f"fps={FPS},scale={info['width']}:{info['height']}:flags=bilinear",
               "-frames:v", str(info["frames"]), "-threads", "2", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    expected = info["frames"] * info["width"] * info["height"] * 3
    if len(raw) != expected:
        available = len(raw) // (info["width"] * info["height"] * 3)
        raise ValueError(f"Video yielded {available}/{info['frames']} frames; choose a shorter duration or a longer source. No padding is performed.")
    # A writable contiguous NCHW CPU buffer avoids hidden reformatting in the
    # measured path. Neither full-video H2D copying nor feature precomputation is
    # performed here: each frame still enters DINO inside the model timer.
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(info["frames"], info["height"], info["width"], 3)
    frames = np.ascontiguousarray(frames.transpose(0, 3, 1, 2))[None]
    if measure_latency:
        info["decode_s"] = time.perf_counter() - started
    info["frame_sha256"] = hashlib.sha256(raw).hexdigest()
    info["decode_command"] = command
    info["frame_buffer_bytes"] = frames.nbytes
    return frames


def validate_latency(latency, frame_count, mode):
    """Reject the old 239-frame contract instead of reporting biased totals."""
    if latency.get("schema_version") != 2 or latency.get("mode") != mode:
        raise ValueError("Benchmark requires the schema_version=2 online timing contract")
    values = latency.get("frame_ms", [])
    if len(values) != frame_count:
        raise ValueError(f"Expected timing for all {frame_count} frames, including frame 0")
    for key in ("wall_s", "ttfa_ms", "setup_ms", "finalize_ms"):
        if not math.isfinite(latency[key]) or latency[key] < 0:
            raise ValueError(f"Invalid timing: {key}")
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Invalid per-frame timing")
    if latency["ttfa_ms"] + .01 < values[0]:
        raise ValueError("Time to first audio must include the first frame")
    if latency["ttfa_ms"] > latency["wall_s"] * 1000 + .01:
        raise ValueError("Time to first audio exceeds the complete request time")
    stages = latency.get("stage_ms", {})
    if mode == "breakdown":
        for name in STAGES:
            stage = stages.get(name, [])
            if len(stage) != frame_count or any(not math.isfinite(v) or v < 0 for v in stage):
                raise ValueError(f"Invalid stage timing: {name}")
        if len(latency.get("overhead_ms", [])) != frame_count:
            raise ValueError("Missing per-frame timing overhead")
    elif stages:
        raise ValueError("E2E runs must not add per-stage synchronization")


def validate_context(latency, requested_mode, frame_count):
    """Check settings applied by the model, not only the intended CLI values."""
    context = latency.get("context", {})
    expected_mode = "sliding" if requested_mode == "swa" else requested_mode
    expected_factor = max(1., frame_count / FPS / 8.) if requested_mode in ("pi", "ntk") else 1.
    expected_window = 8 * FPS * 2 if requested_mode == "swa" else None
    if context.get("mode") != expected_mode:
        raise ValueError(f"Applied context mode {context.get('mode')!r} differs from requested {expected_mode!r}")
    actual_factor = context.get("factor")
    if not isinstance(actual_factor, (int, float)) or not math.isclose(actual_factor, expected_factor, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Applied context factor {actual_factor!r} differs from duration/8 factor {expected_factor}")
    if "window_size" not in context or context["window_size"] != expected_window:
        raise ValueError(f"Applied context window {context.get('window_size')!r} differs from expected {expected_window!r}")
    return context


def validate_decoder_state(model, requested_cuda_graph):
    """Inspect the decoder after finalize, outside the measured request."""
    decoder = getattr(model, "_online_dec", None)
    if decoder is None:
        raise ValueError("Streaming decoder was not created")
    actual = getattr(decoder, "use_cuda_graph", None)
    if not isinstance(actual, bool) or actual != requested_cuda_graph:
        raise ValueError(f"Applied decoder use_cuda_graph={actual!r} differs from requested {requested_cuda_graph}")
    wrapper = getattr(decoder, "_step_graphed", None)
    wrapper_present = wrapper is not None
    if wrapper_present != requested_cuda_graph:
        raise ValueError(f"Decoder graph wrapper present={wrapper_present} differs from requested CUDA graph state")
    eager_step = getattr(decoder, "_step_no_graph", None)
    step_is_eager = eager_step is not None and getattr(decoder, "_step", None) == eager_step
    if not requested_cuda_graph and not step_is_eager:
        raise ValueError("Disabled decoder graph must use the eager decoder step")
    return dict(use_cuda_graph=actual, step_graphed_present=wrapper_present,
                graph_present_after_finalize=getattr(wrapper, "_graph", None) is not None,
                graph_wrapper_disabled=getattr(wrapper, "disable", None),
                step_is_eager_after_finalize=step_is_eager, checked_after_finalize=True)


def describe_record(record):
    import numpy as np
    latency = record["latency"]
    frame_ms = np.asarray(latency["frame_ms"], dtype=np.float64)
    result = {key: record[key] for key in ("dataset", "sample_id", "nfe", "mode", "repeat", "seed", "context_mode", "extension_factor")}
    result.update(duration_seconds=record["duration_seconds"], frames=len(frame_ms),
                  decoder_cuda_graph=record.get("decoder_cuda_graph"),
                  wall_s=latency["wall_s"], rtf=latency["wall_s"] / record["duration_seconds"],
                  ttfa_ms=latency["ttfa_ms"], setup_ms=latency["setup_ms"], finalize_ms=latency["finalize_ms"],
                  frame_mean_ms=float(frame_ms.mean()), frame_p50_ms=float(np.percentile(frame_ms, 50)),
                  frame_p95_ms=float(np.percentile(frame_ms, 95)), frame_p99_ms=float(np.percentile(frame_ms, 99)),
                  frame_deadline_miss_fraction=float(np.mean(frame_ms > 1000 / FPS)),
                  frame0_ms=float(frame_ms[0]),
                  input_decode_s=record["input_decode_s"],
                  decode_plus_inference_s=record["input_decode_s"] + latency["wall_s"],
                  decode_plus_ttfa_ms=record["input_decode_s"] * 1000 + latency["ttfa_ms"],
                  peak_cuda_allocated_bytes=record["peak_cuda_allocated_bytes"],
                  output_samples=record["output_samples"], output_peak=record["output_peak"],
                  output_rms=record["output_rms"])
    for name in STAGES:
        stage = latency.get("stage_ms", {}).get(name)
        result[f"{name}_mean_ms"] = float(np.mean(stage)) if stage is not None else None
        result[f"{name}_p95_ms"] = float(np.percentile(stage, 95)) if stage is not None else None
    result["overhead_mean_ms"] = float(np.mean(latency["overhead_ms"])) if record["mode"] == "breakdown" else None
    return result


def write_csv(path, records, fields=None):
    if not records:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(output, records):
    import numpy as np
    per_run = [describe_record(record) for record in records]
    write_csv(output / "per_run.csv", per_run)
    fields = ["dataset", "sample_id", "mode", "nfe", "repeat", "frame_index", "video_seconds", "frame_ms",
              "before_ar_ms", "ar_ms", "diffusion_ms", "vae_ms", "overhead_ms"]
    with (output / "per_frame.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            latency = record["latency"]
            for index, value in enumerate(latency["frame_ms"]):
                row = {key: record[key] for key in ("dataset", "sample_id", "mode", "nfe", "repeat")}
                row.update(frame_index=index, video_seconds=index / FPS, frame_ms=value)
                for name in STAGES:
                    row[f"{name}_ms"] = latency["stage_ms"][name][index] if record["mode"] == "breakdown" else None
                row["overhead_ms"] = latency["overhead_ms"][index] if record["mode"] == "breakdown" else None
                writer.writerow(row)
    summary = []
    for mode, nfe in sorted({(record["mode"], record["nfe"]) for record in records}):
        group = [record for record in records if (record["mode"], record["nfe"]) == (mode, nfe)]
        frames = np.asarray([value for record in group for value in record["latency"]["frame_ms"]])
        row = dict(dataset=group[0]["dataset"], mode=mode, nfe=nfe, repeats=len(group),
                   decoder_cuda_graph=group[0].get("decoder_cuda_graph"),
                   context_mode=group[0]["context_mode"], extension_factor=group[0]["extension_factor"],
                   duration_seconds=group[0]["duration_seconds"], frames_per_run=len(group[0]["latency"]["frame_ms"]),
                   mean_wall_s=float(np.mean([record["latency"]["wall_s"] for record in group])),
                   mean_rtf=float(np.mean([record["latency"]["wall_s"] / record["duration_seconds"] for record in group])),
                   mean_ttfa_ms=float(np.mean([record["latency"]["ttfa_ms"] for record in group])),
                   min_ttfa_ms=min(record["latency"]["ttfa_ms"] for record in group),
                   max_ttfa_ms=max(record["latency"]["ttfa_ms"] for record in group),
                   mean_setup_ms=float(np.mean([record["latency"]["setup_ms"] for record in group])),
                   mean_finalize_ms=float(np.mean([record["latency"]["finalize_ms"] for record in group])),
                   frame_mean_ms=float(frames.mean()), frame_p95_ms=float(np.percentile(frames, 95)),
                   frame_deadline_miss_fraction=float(np.mean(frames > 1000 / FPS)),
                   input_decode_s=group[0]["input_decode_s"])
        for name in STAGES:
            stage = [value for record in group for value in record["latency"].get("stage_ms", {}).get(name, [])]
            row[f"{name}_mean_ms"] = float(np.mean(stage)) if stage else None
            row[f"{name}_p95_ms"] = float(np.percentile(stage, 95)) if stage else None
        summary.append(row)
    dump(output / "summary.json", summary)
    write_csv(output / "summary.csv", summary)
    return summary


def run(args):
    info = resolve_input(args)
    context_mode = resolve_context_mode(args.context_mode, num_frames=info["frames"])
    assets = load_assets(args.assets, args.dataset)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    frames_array = decode_input(info)
    dump(args.output / "input.json", info)
    model, dino, options, environment = load_runtime(args.dataset, args.gpu, assets=assets)
    import numpy as np
    import torch
    frames = torch.from_numpy(frames_array)
    modes = ["e2e", "breakdown"] if args.mode == "both" else [args.mode]
    nfe_values = list(dict.fromkeys(args.nfe))
    environment.update(benchmark_schema_version=2, benchmark_script=str(Path(__file__).resolve()),
                       benchmark_arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                       original_duration_seconds=8., effective_duration_seconds=info["duration_seconds"],
                       context_mode=context_mode, requested_modes=modes,
                       decoder_cuda_graph=args.decoder_cuda_graph,
                       decoder_state_note="Inspected after finalize for every warmup/run. Finalize clears the captured graph even when CUDA graphs are enabled; wrapper presence and use_cuda_graph distinguish the modes.",
                       warmup_full_clips_per_mode_nfe=args.warmup, timing_scope=
                       "Starts before per-request cache/decoder reset; includes frame 0, all frame processing and finalization. "
                       "Predecoded CPU frames -> H2D -> DINO/PCA/aggregation -> AR -> ECT -> GPU waveform. "
                       "Model loading, warmup, input-video decoding, output GPU-to-CPU copying and file writing excluded.",
                       first_frame_note="frame_ms[0] includes first-frame compute; ttfa_ms also includes per-request setup. No first tokens are discarded.",
                       full_call_scope="wall_s includes per-request setup, all frames and finalization; each request includes any decoder graph recapture.",
                       breakdown_note="Separate runs add CUDA synchronization between stages; their wall times are not uninstrumented E2E measurements.",
                       decode_note="Input is decoded once before all runs. decode_plus_* fields add that one measured decode cost to each run; they are sums, not concurrent streaming decode measurements.",
                       stage_definitions=dict(before_ar="Frame H2D, DINO, PCA, frame delta and vision aggregation",
                                              ar="BOS/previous-audio transformer and video transformer calls",
                                              diffusion="Condition concatenation, ECT sampler and diffusion head",
                                              vae="Latent denormalization, streaming VAE decoder and waveform assembly"))
    dump(args.output / "environment.json", environment)
    options.update(context_mode=context_mode, original_duration_seconds=8., video_fps=float(FPS), measure_latency=True,
                   decoder_use_cuda_graph=args.decoder_cuda_graph)
    warmups, records = [], []
    expected_samples = info["frames"] * (SR // FPS)
    with torch.inference_mode():
        for mode in modes:
            for nfe in nfe_values:
                options["latency_mode"] = mode
                for index in range(args.warmup):
                    reset_seed(args.seed + 10000 + index, torch, np)
                    started = time.perf_counter()
                    actual_head_calls = None
                    if index == 0:
                        with count_head_calls(model) as counter:
                            seq, wave, latency = model.online_sample_tokens_from_video(frames, dino, num_steps=nfe, **options)
                        actual_head_calls = counter["calls"]
                        if actual_head_calls != info["frames"] * nfe:
                            raise RuntimeError(f"NFE mismatch: {actual_head_calls} actual head calls != {info['frames']} frames * {nfe}")
                    else:
                        seq, wave, latency = model.online_sample_tokens_from_video(frames, dino, num_steps=nfe, **options)
                    torch.cuda.synchronize(options["device"])
                    validate_latency(latency, info["frames"], mode)
                    context = validate_context(latency, context_mode, info["frames"])
                    decoder_state = validate_decoder_state(model, args.decoder_cuda_graph)
                    if wave.shape != (1, 2, expected_samples) or not torch.isfinite(wave).all().item():
                        raise RuntimeError("Invalid warmup waveform")
                    warmups.append(dict(mode=mode, nfe=nfe, index=index, frames=info["frames"], wall_s=latency["wall_s"],
                                        validation_inclusive_s=time.perf_counter() - started, ttfa_ms=latency["ttfa_ms"],
                                        actual_head_calls=actual_head_calls, context=context,
                                        decoder_cuda_graph=args.decoder_cuda_graph, decoder_state=decoder_state))
                    dump(args.output / "warmup.json", warmups)
                    print(f"WARMUP {args.dataset} {mode} NFE={nfe} {index+1}/{args.warmup}: {latency['wall_s']:.3f}s", flush=True)
                    del seq, wave
                for repeat in range(args.repeats):
                    seed = args.seed + repeat
                    reset_seed(seed, torch, np)
                    torch.cuda.synchronize(options["device"])
                    torch.cuda.reset_peak_memory_stats(options["device"])
                    seq, wave, latency = model.online_sample_tokens_from_video(frames, dino, num_steps=nfe, **options)
                    validate_latency(latency, info["frames"], mode)
                    context = validate_context(latency, context_mode, info["frames"])
                    decoder_state = validate_decoder_state(model, args.decoder_cuda_graph)
                    peak_memory = torch.cuda.max_memory_allocated(options["device"])
                    waveform = wave[0].float().cpu().numpy().T.copy()
                    if waveform.shape != (expected_samples, 2) or not np.isfinite(waveform).all():
                        raise RuntimeError("Invalid measured waveform")
                    record = dict(dataset=args.dataset, sample_id=info["sample_id"], mode=mode, nfe=nfe, repeat=repeat,
                                  seed=seed, context_mode=context_mode, extension_factor=context["factor"], applied_context=context,
                                  decoder_cuda_graph=args.decoder_cuda_graph, decoder_state=decoder_state,
                                  duration_seconds=info["duration_seconds"], input_decode_s=info["decode_s"],
                                  peak_cuda_allocated_bytes=peak_memory, output_samples=len(waveform),
                                  output_peak=float(np.abs(waveform).max()), output_rms=float(np.sqrt(np.mean(waveform.astype(np.float64)**2))),
                                  finite=True, latency=latency, recorded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                    stem = f"{mode}_nfe{nfe}_repeat{repeat:03d}"
                    if args.save_audio and repeat == 0:
                        import soundfile as sf
                        media = args.output / "audio"
                        media.mkdir(exist_ok=True)
                        sf.write(media / f"{stem}.wav", waveform, SR, subtype="FLOAT")
                        torch.save(seq.float().cpu(), media / f"{stem}_latents.pt")
                        record["audio"] = str((media / f"{stem}.wav").relative_to(args.output))
                    dump(args.output / "runs" / f"{stem}.json", record)
                    records.append(record)
                    summarize(args.output, records)
                    print(f"DONE {args.dataset} {mode} NFE={nfe} repeat={repeat}: "
                          f"total={latency['wall_s']:.3f}s RTF={latency['wall_s']/info['duration_seconds']:.3f} "
                          f"TTFA={latency['ttfa_ms']:.2f}ms", flush=True)
                    del seq, wave, waveform
    environment["decoder_state_after_last_run"] = decoder_state
    environment["gpu_status_after"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader"], text=True)
    dump(args.output / "environment.json", environment)
    print(json.dumps(summarize(args.output, records), indent=2), flush=True)


if __name__ == "__main__":
    argument_parser = parser()
    arguments = argument_parser.parse_args()
    try:
        run(arguments)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        argument_parser.error(str(error))
