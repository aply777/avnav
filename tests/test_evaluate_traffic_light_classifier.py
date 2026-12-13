"""Pure validation-diagnostic checks for traffic-light crop scoring."""

from __future__ import annotations

from tools.evaluate_traffic_light_classifier import distance_band, selective_metrics, size_band


def test_size_bands_do_not_hide_tiny_lights() -> None:
    assert [size_band(size) for size in (4, 7, 8, 15, 16)] == [
        "<8 px",
        "<8 px",
        "8-15 px",
        "8-15 px",
        ">=16 px",
    ]


def test_distance_bands_include_missing_distance() -> None:
    assert [distance_band(distance) for distance in (None, 5, 10, 20, 40)] == [
        "unknown distance",
        "0-10 m",
        "10-20 m",
        "20-40 m",
        ">=40 m",
    ]


def test_selective_metrics_keep_rejected_readable_samples_in_denominator() -> None:
    predictions = [
        {"truth": "red", "predicted": "red", "short_side_px": 12, "confidence": 0.99},
        {"truth": "green", "predicted": "red", "short_side_px": 12, "confidence": 0.95},
        {"truth": "amber", "predicted": "amber", "short_side_px": 5, "confidence": 0.99},
        {"truth": "unknown", "predicted": "red", "short_side_px": 12, "confidence": 0.8},
        {"truth": "unknown", "predicted": "green", "short_side_px": 4, "confidence": 0.99},
    ]

    report = selective_metrics(predictions, minimum_short_side_px=10, minimum_confidence=0.9)

    assert report["known_total"] == 3
    assert report["known_accepted"] == 2
    assert report["known_correct_accepted"] == 1
    assert report["known_coverage"] == 2 / 3
    assert report["accepted_accuracy"] == 0.5
    assert report["correct_over_all_known"] == 1 / 3
    assert report["accepted_by_true_state"] == {"amber": 0, "green": 1, "red": 1}
    assert report["red_total"] == 1
    assert report["red_true_positive"] == 1
    assert report["red_recall_over_all"] == 1.0
    assert report["non_red_accepted"] == 1
    assert report["false_red_on_known_non_red"] == 1
    assert report["false_red_rate_on_accepted_non_red"] == 1.0
    assert report["unknown_total"] == 2
    assert report["unknown_accepted"] == 0
    assert report["unknown_predicted_red_accepted"] == 0


def test_selective_metrics_count_abstained_red_and_accepted_unknown_red() -> None:
    predictions = [
        {"truth": "red", "predicted": "red", "short_side_px": 5, "confidence": 0.99},
        {"truth": "red", "predicted": "green", "short_side_px": 12, "confidence": 0.99},
        {"truth": "unknown", "predicted": "red", "short_side_px": 12, "confidence": 0.99},
    ]

    report = selective_metrics(predictions, minimum_short_side_px=10, minimum_confidence=0.9)

    assert report["red_total"] == 2
    assert report["red_true_positive"] == 0
    assert report["red_recall_over_all"] == 0.0
    assert report["non_red_accepted"] == 0
    assert report["false_red_rate_on_accepted_non_red"] is None
    assert report["unknown_accepted"] == 1
    assert report["unknown_predicted_red_accepted"] == 1
