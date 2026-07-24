import json

from scripts.summarize_clipping import summarize


def test_summarize_clipping_aggregates_micro_and_step_statistics(tmp_path):
    events = tmp_path / "privacy_events.jsonl"
    payloads = [
        {
            "event_type": "training_mechanism_release",
            "step": 1,
            "method": "baseline",
            "num_directions": 64,
            "realized_batch_size": 4,
            "clip_threshold_used": 5.0,
            "epsilon": 0.5,
            "delta": 1e-5,
            "noise_multiplier": 2.0,
            "non_private_diagnostics": {
                "num_clipped": 1,
                "exact_clipped_fraction": 0.25,
                "coefficient_norm_summary": {"mean": 2.0},
                "norm_quantiles": {"p95": 6.0},
                "clipping_relative_l2_error": 0.1,
                "realized_signal_to_noise_l2_ratio": 3.0,
            },
        },
        {
            "event_type": "training_mechanism_release",
            "step": 2,
            "method": "baseline",
            "num_directions": 64,
            "realized_batch_size": 6,
            "clip_threshold_used": 5.0,
            "epsilon": 2.0,
            "delta": 1e-5,
            "noise_multiplier": 2.0,
            "non_private_diagnostics": {
                "num_clipped": 3,
                "exact_clipped_fraction": 0.5,
                "coefficient_norm_summary": {"mean": 4.0},
                "norm_quantiles": {"p95": 8.0},
                "clipping_relative_l2_error": 0.3,
                "realized_signal_to_noise_l2_ratio": 1.0,
            },
        },
    ]
    events.write_text("".join(json.dumps(item) + "\n" for item in payloads))

    result = summarize(tmp_path)

    assert result["mechanism_steps"] == 2
    assert result["total_realized_examples"] == 10
    assert result["total_clipped_examples"] == 4
    assert result["micro_average_exact_clipped_fraction"] == 0.4
    assert result["per_step_exact_clipped_fraction"]["mean"] == 0.375
    assert result["coefficient_norm_mean"]["mean"] == 3.0
    assert result["realized_signal_to_noise_l2_ratio"]["mean"] == 2.0
    assert result["final_epsilon"] == 2.0
