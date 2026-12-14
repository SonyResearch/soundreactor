"""CPU checks for benchmark selection and measurement accounting."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("benchmark", SCRIPTS / "benchmark.py")
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


def arguments(tmp_path, *extra):
    video = tmp_path / "original.mp4"
    video.touch()
    return benchmark.parser().parse_args(["--dataset", "ogame", "--assets", str(tmp_path / "assets.json"), "--video", str(video), "--output", str(tmp_path / "output"), *extra])


def latency(mode="e2e"):
    return dict(schema_version=2, mode=mode, frame_ms=[40., 20.], ttfa_ms=50., setup_ms=10., finalize_ms=5., wall_s=.075,
                stage_ms={name: [5., 4.] for name in benchmark.STAGES} if mode == "breakdown" else {},
                overhead_ms=[20., 4.] if mode == "breakdown" else [])


def test_full_frame_count_is_required():
    with pytest.raises(ValueError, match="including frame 0"):
        benchmark.validate_latency(latency(), 3, "e2e")
    old = latency()
    old.pop("schema_version")
    with pytest.raises(ValueError, match="schema_version"):
        benchmark.validate_latency(old, 2, "e2e")


def test_first_audio_includes_first_frame_and_cannot_exceed_request():
    values = latency()
    values["ttfa_ms"] = 20.
    with pytest.raises(ValueError, match="include the first frame"):
        benchmark.validate_latency(values, 2, "e2e")
    values["ttfa_ms"] = 100.
    with pytest.raises(ValueError, match="exceeds"):
        benchmark.validate_latency(values, 2, "e2e")


def test_modes_cannot_be_mislabeled():
    values = latency("breakdown")
    values["mode"] = "e2e"
    with pytest.raises(ValueError, match="per-stage synchronization"):
        benchmark.validate_latency(values, 2, "e2e")
    values = latency("breakdown")
    values["stage_ms"]["vae"] = [5.]
    with pytest.raises(ValueError, match="vae"):
        benchmark.validate_latency(values, 2, "breakdown")


def test_warmup_cannot_be_disabled(tmp_path):
    with pytest.raises(SystemExit):
        arguments(tmp_path, "--warmup", "0")


def test_decoder_cuda_graph_switch_defaults_to_existing_behavior(tmp_path):
    assert arguments(tmp_path).decoder_cuda_graph is True
    assert arguments(tmp_path, "--decoder-cuda-graph").decoder_cuda_graph is True
    assert arguments(tmp_path, "--no-decoder-cuda-graph").decoder_cuda_graph is False


def test_disabled_decoder_graph_requires_real_eager_state():
    from types import SimpleNamespace
    eager = lambda value: value
    decoder = SimpleNamespace(use_cuda_graph=False, _step_graphed=None, _step=eager, _step_no_graph=eager)
    model = SimpleNamespace(_online_dec=decoder)
    state = benchmark.validate_decoder_state(model, False)
    assert state["use_cuda_graph"] is False
    assert state["step_graphed_present"] is False
    assert state["graph_present_after_finalize"] is False
    assert state["step_is_eager_after_finalize"] is True
    decoder._step_graphed = SimpleNamespace(_graph=None, disable=False)
    with pytest.raises(ValueError, match="wrapper"):
        benchmark.validate_decoder_state(model, False)
    decoder._step_graphed = None
    decoder.use_cuda_graph = True
    with pytest.raises(ValueError, match="use_cuda_graph"):
        benchmark.validate_decoder_state(model, False)


def test_enabled_decoder_graph_allows_graph_reset_after_finalize():
    from types import SimpleNamespace
    eager = lambda value: value
    decoder = SimpleNamespace(use_cuda_graph=True, _step_graphed=SimpleNamespace(_graph=None, disable=False),
                              _step=eager, _step_no_graph=eager)
    state = benchmark.validate_decoder_state(SimpleNamespace(_online_dec=decoder), True)
    assert state["step_graphed_present"] is True
    assert state["graph_present_after_finalize"] is False


def test_manifest_long_duration_uses_original_media(tmp_path):
    original = tmp_path / "original.mp4"
    original.touch()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": [{"id": "example", "dataset": "ogame", "source": original.name,
                                                "start_seconds": 2., "duration_seconds": 8., "frame_cache": "short.npy"}]}))
    args = benchmark.parser().parse_args(["--dataset", "ogame", "--assets", str(tmp_path / "assets.json"), "--manifest", str(manifest), "--sample-id", "example",
                                         "--duration", "16.01", "--output", str(tmp_path / "output")])
    result = benchmark.resolve_input(args)
    assert result["source"] == str(original)
    assert result["frames"] == 480
    assert result["duration_seconds"] == 16.
    assert result["requested_duration_seconds"] == 16.01
    assert result["start_seconds"] == 2.


def test_asset_paths_resolve_relative_to_config(tmp_path):
    assets = tmp_path / "assets.json"
    assets.write_text(json.dumps({"ogame": {"pca": "weights/pca.pth"}, "vggsound": {"pca": "/weights/vgg.pth"}}))
    assert benchmark.load_assets(assets, "ogame") == {"pca": str(tmp_path / "weights/pca.pth")}
    assert benchmark.load_assets(assets, "vggsound") == {"pca": "/weights/vgg.pth"}
    assets.write_text(json.dumps({"cfg": 3.}))
    with pytest.raises(ValueError, match="Unknown asset keys"):
        benchmark.load_assets(assets, "ogame")


@pytest.mark.parametrize("mode", ["pi", "ntk"])
def test_context_factor_checks_actual_model_settings(mode):
    values = {"context": {"mode": mode, "factor": 2., "window_size": None}}
    assert benchmark.validate_context(values, mode, 480)["factor"] == 2.
    values["context"]["factor"] = 1.
    with pytest.raises(ValueError, match="factor"):
        benchmark.validate_context(values, mode, 480)


def test_context_mode_and_window_are_checked():
    values = {"context": {"mode": "sliding", "factor": 1., "window_size": 480}}
    benchmark.validate_context(values, "swa", 720)
    values["context"]["window_size"] = 240
    with pytest.raises(ValueError, match="window"):
        benchmark.validate_context(values, "swa", 720)
    with pytest.raises(ValueError, match="mode"):
        benchmark.validate_context(values, "none", 720)


def test_warmup_head_counter_is_restored_after_failure():
    from types import SimpleNamespace

    class Head:
        def inference(self, value):
            return value * 2

    head = Head()
    model = SimpleNamespace(diffloss=SimpleNamespace(diffusion_head=head))
    with pytest.raises(RuntimeError, match="generation failed"):
        with benchmark.count_head_calls(model) as counter:
            assert head.inference(3) == 6
            assert head.inference(5) == 10
            assert counter["calls"] == 2
            raise RuntimeError("generation failed")
    assert "inference" not in vars(head)
    assert head.inference(3) == 6


def test_summary_preserves_startup_and_keeps_profiled_runs_separate(tmp_path):
    records = []
    for mode in ("e2e", "breakdown"):
        records.append(dict(dataset="ogame", sample_id="example", nfe=1, mode=mode, repeat=0, seed=5031,
                            context_mode="none", extension_factor=1., duration_seconds=2 / 30, input_decode_s=.2,
                            peak_cuda_allocated_bytes=1, output_samples=3200, output_peak=.1, output_rms=.01,
                            latency=latency(mode)))
    summary = benchmark.summarize(tmp_path, records)
    assert len(summary) == 2
    assert {row["mode"] for row in summary} == {"e2e", "breakdown"}
    for row in summary:
        assert row["frame_mean_ms"] == 30.  # Includes the slower first frame.
        assert row["mean_ttfa_ms"] == 50.
        assert row["mean_wall_s"] == .075  # Includes setup and finalization.
    assert next(row for row in summary if row["mode"] == "e2e")["vae_mean_ms"] is None
    per_run = benchmark.describe_record(records[0])
    assert per_run["decode_plus_inference_s"] == pytest.approx(.275)
    assert per_run["decode_plus_ttfa_ms"] == 250.
    import csv
    frames = list(csv.DictReader((tmp_path / "per_frame.csv").open()))
    assert len(frames) == 4
    assert [row["frame_index"] for row in frames] == ["0", "1", "0", "1"]
