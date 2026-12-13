"""Tests for the live-runner's display-only Pipeline telemetry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from avnav.core.common import (
    CameraIntrinsics,
    ControlCommand,
    DrivingMode,
    LaneResult,
    NavigationDecision,
    ObjectClass,
    PerceptionResult,
    SafetyLevel,
    SafetyState,
    SegmentationClass,
    SensorFrame,
    SignClass,
    TrackedObject,
    TrafficSign,
)
from avnav.core.control.pid_controller import PIDController
from avnav.core.navigation.intersection_navigator import RoutePath
from avnav.core.perception.traffic_light_classifier import (
    TrafficLightColourPrediction,
    TrafficLightReading,
)
from avnav.core.pipeline import Pipeline
from tools.run_webots_pipeline import (
    _SEGMENTATION_COLOURS_BGR,
    TELEMETRY_FIELDS,
    _combined_preview,
    _project_ground_points,
    _save_debug_bundle,
    _semantic_view,
    _status_line,
    _window_due,
    build_demo_speed_planner,
    build_sign_recogniser,
    build_traffic_light_classifier,
    hud_reading,
    load_module_class,
    telemetry_row,
)


def test_a_straight_camera_frame_centreline_projects_to_the_centre_column() -> None:
    """V1 follows Week 7's camera-ground projection for the fresh perceived lane."""
    camera = CameraIntrinsics(100.0, 120.0, 80.0, 40.0, 1.5, 0.0, 1.72)

    pixels = _project_ground_points(
        ((2.0, 0.0), (5.0, 0.0), (10.0, 0.0)), camera, vehicle_frame=False
    )

    assert pixels[:, 0].tolist() == [80, 80, 80]


def test_a_rear_axle_path_is_shifted_to_the_camera_before_projection() -> None:
    """Lane-map and route points use the rear axle, 1.72 m behind the camera."""
    camera = CameraIntrinsics(100.0, 120.0, 80.0, 40.0, 1.5, 0.0, 1.72)

    camera_pixel = _project_ground_points(((5.0, 0.0),), camera, vehicle_frame=False)
    axle_pixel = _project_ground_points(((5.0, 0.0),), camera, vehicle_frame=True)

    assert camera_pixel.tolist() == [[80, 76]]
    assert axle_pixel.tolist() == [[80, 95]]


def test_status_line_reports_pipeline_outputs_without_ground_truth() -> None:
    """The live display uses only data already produced by the runtime pipeline."""
    pipeline = Pipeline()
    pipeline.last_perception = PerceptionResult(
        frame_id=12,
        timestamp=3.0,
        lane=LaneResult(lateral_offset=0.1, heading_error=0.0, valid=True),
        signs=[TrafficSign(cls=SignClass.STOP, bbox=(1.0, 2.0, 3.0, 4.0), score=0.9)],
        lead=TrackedObject(
            track_id=4,
            cls=ObjectClass.VEHICLE,
            bbox=(1.0, 2.0, 3.0, 4.0),
            score=0.8,
            distance_m=8.5,
        ),
        safety=SafetyState(level=SafetyLevel.SLOW_DOWN, trigger_id=4, trigger_distance=8.5),
    )
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.SLOW,
        target_speed=3.0,
        reason="safety_slow_down",
    )

    command = ControlCommand(steering=-0.08, throttle=0.25, brake=0.0)
    line = _status_line(pipeline, speed=2.5, command=command)

    assert "frame=12" in line
    assert "lane=valid" in line
    assert "safety=slow_down" in line
    assert "lead=vehicle@8.5m" in line
    assert "signs=stop" in line
    assert "mode=slow" in line
    assert "reason=safety_slow_down" in line
    assert "offset=+0.100m" in line
    assert "heading=+0.000rad" in line
    assert "speed=2.50m/s" in line
    assert "control=lane_tracking" in line
    assert "steer=-0.080" in line
    assert "throttle=0.250" in line
    assert "brake=0.000" in line


def test_status_line_distinguishes_lane_loss_stop_from_navigation_intent() -> None:
    """A stopped actuator path must not look like active lane following in the log."""
    pipeline = Pipeline()
    pipeline.last_perception = PerceptionResult(
        frame_id=20,
        timestamp=4.0,
        lane=LaneResult(lateral_offset=0.0, heading_error=0.0, valid=False),
    )
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW,
        target_speed=8.0,
        reason="default_cruise",
    )
    command = ControlCommand(steering=0.0, throttle=0.0, brake=1.0)

    line = _status_line(pipeline, speed=0.4, command=command)

    assert "mode=lane_follow" in line
    assert "control=lane_lost_stop" in line
    assert "brake=1.000" in line


def test_status_line_labels_an_explicit_navigation_stop() -> None:
    """A safety STOP is distinct from a controller stop caused by lane loss."""
    pipeline = Pipeline()
    pipeline.last_perception = PerceptionResult(
        frame_id=30,
        timestamp=5.0,
        lane=LaneResult(lateral_offset=0.2, heading_error=-0.1, valid=True),
    )
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.STOP,
        target_speed=0.0,
        reason="safety_stop",
    )
    command = ControlCommand(steering=0.0, throttle=0.0, brake=1.0)

    line = _status_line(pipeline, speed=1.0, command=command)

    assert "control=decision_stop" in line
    assert "reason=safety_stop" in line


def test_semantic_view_uses_distinct_project_class_colours() -> None:
    """The dedicated window must not collapse road, lane and actors into one colour."""
    pipeline = Pipeline()
    pipeline.last_segmentation = np.zeros((80, 640), dtype=np.uint8)
    pipeline.last_segmentation[40, 300] = SegmentationClass.ROAD
    pipeline.last_segmentation[40, 310] = SegmentationClass.LANE_LINE
    pipeline.last_segmentation[40, 320] = SegmentationClass.VEHICLE
    pipeline.last_segmentation[40, 330] = SegmentationClass.PEDESTRIAN
    pipeline.last_segmentation[40, 340] = SegmentationClass.OBSTACLE

    view = _semantic_view(pipeline, (80, 640, 3))

    for column, label in (
        (300, SegmentationClass.ROAD),
        (310, SegmentationClass.LANE_LINE),
        (320, SegmentationClass.VEHICLE),
        (330, SegmentationClass.PEDESTRIAN),
        (340, SegmentationClass.OBSTACLE),
    ):
        assert tuple(view[40, column]) == _SEGMENTATION_COLOURS_BGR[label]


def test_combined_preview_places_rgb_and_segmentation_side_by_side() -> None:
    """A saved rehearsal image contains both observable runtime views."""
    pipeline = Pipeline()
    rgb = np.zeros((80, 640, 3), dtype=np.uint8)

    preview = _combined_preview(rgb, pipeline)

    assert preview.shape == (80, 1288, 3)


def test_a_coasting_track_is_drawn_dashed_with_its_id_and_predicted(monkeypatch) -> None:
    """Through a short occlusion the TA sees the same id ride on a dashed, predicted box."""
    from dataclasses import replace

    import tools.run_webots_pipeline as runner

    texts = []
    put_text = runner.cv2.putText

    def recording_put_text(view, text, *args):
        texts.append(text)
        return put_text(view, text, *args)

    monkeypatch.setattr(runner.cv2, "putText", recording_put_text)
    pipeline = _perceived_pipeline()
    measured = TrackedObject(
        track_id=3,
        cls=ObjectClass.PEDESTRIAN,
        bbox=(20.0, 100.0, 100.0, 140.0),
        score=0.9,
        distance_m=12.4,
    )
    coasting = replace(measured, track_id=4, bbox=(120.0, 100.0, 200.0, 140.0), time_since_update=2)
    pipeline.last_perception.objects = [measured, coasting]

    view = runner._overlay_view(np.zeros((200, 300, 3), np.uint8), pipeline)

    colour = runner._OBJECT_COLOURS_BGR["pedestrian"]
    assert tuple(view[100, 124]) == colour  # the coasting box's first dash, from its corner
    assert tuple(view[100, 132]) == (0, 0, 0)  # and the gap after it
    assert tuple(view[100, 32]) == colour  # the measured box is solid there
    assert "pedestrian #4 predicted 12.4m" in texts
    assert "pedestrian #3 12.4m" in texts


def _has_colour(region: np.ndarray, colour: tuple[int, int, int]) -> bool:
    return bool(np.all(region == np.asarray(colour, np.uint8), axis=-1).any())


def test_both_views_name_the_path_colours_in_their_top_right_corner() -> None:
    """The green, cyan and blue lines are keyed where the TA can read them (#62, V1)."""
    import tools.run_webots_pipeline as runner

    camera = CameraIntrinsics(320.0, 320.0, 320.0, 160.0, 1.5, 0.0, 1.72)
    pipeline = _perceived_pipeline()
    rgb = np.zeros((320, 640, 3), np.uint8)

    for view in (
        runner._overlay_view(rgb, pipeline, camera=camera),
        _semantic_view(pipeline, rgb.shape, camera),
    ):
        corner = view[:64, 480:]
        for colour in runner._RUNTIME_PATH_COLOURS_BGR.values():
            assert _has_colour(corner, colour)
        assert not _has_colour(view[:64, :480], runner._RUNTIME_PATH_COLOURS_BGR["lane_map"])


def test_without_a_camera_no_path_is_drawn_and_none_is_keyed() -> None:
    import tools.run_webots_pipeline as runner

    view = _semantic_view(_perceived_pipeline(), (320, 640, 3))

    assert not _has_colour(view, runner._RUNTIME_PATH_COLOURS_BGR["lane_map"])


def test_the_views_video_is_timed_by_simulation_time(monkeypatch, tmp_path: Path) -> None:
    """Frame k shows the views drawn by k / fps seconds, however fast Webots ran."""
    import tools.run_webots_pipeline as runner

    written = []

    class _Writer:
        def __init__(self, path, fourcc, fps, size) -> None:
            assert (fps, size) == (10.0, (4, 2))

        def isOpened(self) -> bool:
            return True

        def write(self, image: np.ndarray) -> None:
            written.append(int(image[0, 0, 0]))

        def release(self) -> None:
            written.append("released")

    monkeypatch.setattr(runner.cv2, "VideoWriter", _Writer)
    recorder = runner.ViewRecorder(tmp_path / "views.mp4", fps=10.0)

    recorder.advance(0.0)  # nothing drawn yet, so no frame
    recorder.show(np.full((2, 4, 3), 1, np.uint8))
    recorder.advance(0.0)
    recorder.advance(0.25)
    recorder.show(np.full((2, 4, 3), 2, np.uint8))
    recorder.advance(0.3)
    recorder.close()

    assert written == [1, 1, 1, 2, "released"]
    assert recorder.frames == 4


@pytest.mark.parametrize(
    ("name", "codec"), [("v.mkv", "FFV1"), ("v.avi", "MJPG"), ("v.mp4", "mp4v")]
)
def test_the_views_video_codec_follows_the_file_suffix(
    monkeypatch, tmp_path: Path, name: str, codec: str
) -> None:
    """A take to be stacked later is lossless; an .mp4 plays as it is."""
    import tools.run_webots_pipeline as runner

    fourccs = []

    class _Writer:
        def __init__(self, path, fourcc, fps, size) -> None:
            fourccs.append(fourcc)

        def isOpened(self) -> bool:
            return True

        def write(self, image: np.ndarray) -> None:
            pass

    monkeypatch.setattr(runner.cv2, "VideoWriter", _Writer)
    recorder = runner.ViewRecorder(tmp_path / name)
    recorder.show(np.zeros((2, 4, 3), np.uint8))
    recorder.advance(0.0)

    assert fourccs == [runner.cv2.VideoWriter_fourcc(*codec)]


def test_the_speedometer_and_minimap_are_read_once_webots_has_saved_them(
    monkeypatch, tmp_path: Path
) -> None:
    """Each overlay's picture is read on the tick after it was asked for, into its video."""
    import cv2

    import tools.run_webots_pipeline as runner

    shown = []
    monkeypatch.setattr(
        runner.ViewRecorder, "show", lambda self, image: shown.append((self.path.name, image.shape))
    )
    recorder = runner.OverlayRecorder(tmp_path / "take_views.mkv")
    recorder.request(lambda directory: ["hud", "minimap"], 0.1)

    recorder.collect(0.11)  # Webots has written neither yet: nothing is read, both pending
    cv2.imwrite(str(recorder.directory / "hud.png"), np.zeros((160, 320, 3), np.uint8))
    recorder.collect(0.12)
    cv2.imwrite(str(recorder.directory / "minimap.png"), np.zeros((220, 220, 3), np.uint8))
    recorder.collect(0.13)
    recorder.collect(0.14)  # nothing new asked for, nothing read again
    directory = recorder.directory
    recorder.close()

    assert shown == [
        ("take_views_hud.mkv", (160, 320, 3)),
        ("take_views_minimap.mkv", (220, 220, 3)),
    ]
    assert not directory.exists()


def _fake_video_writers(monkeypatch, runner) -> dict[str, list[int]]:
    """Replace cv2.VideoWriter: each video's frames, as the first pixel's value."""
    videos: dict[str, list[int]] = {}

    class _Writer:
        def __init__(self, path, fourcc, fps, size) -> None:
            self.frames = videos.setdefault(Path(path).name, [])

        def isOpened(self) -> bool:
            return True

        def write(self, image: np.ndarray) -> None:
            self.frames.append(int(image[0, 0, 0]))

        def release(self) -> None:
            pass

    monkeypatch.setattr(runner.cv2, "VideoWriter", _Writer)
    return videos


def test_the_speedometer_changes_in_the_same_video_frame_as_the_views(
    monkeypatch, tmp_path: Path
) -> None:
    """#88 review: at a refresh due exactly on a frame, the HUD video was one frame late.

    Ticks every 10 ms, 25 fps, a refresh every 0.1 s. At 0.20 s the views and the
    speedometer both change from 1 to 2; Webots writes the new speedometer image only
    during the next step. Frame 5 (0.20 s) must show 2 in both videos.
    """
    import cv2

    import tools.run_webots_pipeline as runner

    videos = _fake_video_writers(monkeypatch, runner)
    views = runner.ViewRecorder(tmp_path / "take_views.mkv")
    overlays = runner.OverlayRecorder(tmp_path / "take_views.mkv")
    asked: list[int] = []
    for tick in range(31):
        t = tick * 0.01
        overlays.collect(t)
        refresh = tick % 10 == 0
        state = 2 if t >= 0.2 - 1e-9 else 1
        if refresh:
            views.show(np.full((2, 2, 3), state, np.uint8))
        views.advance(t)
        if refresh:
            overlays.request(lambda directory: ["hud"], t)  # the runner asks after drawing
            asked = [state]
        overlays.advance(t)
        for value in asked:  # Webots writes the image during the step
            cv2.imwrite(str(overlays.directory / "hud.png"), np.full((2, 2, 3), value, np.uint8))
        asked = []
    overlays.close()

    assert videos["take_views.mkv"][4:6] == [1, 2]
    assert videos["take_views_hud.mkv"][4:6] == [1, 2]
    assert len(videos["take_views_hud.mkv"]) == len(videos["take_views.mkv"]) == 8


def test_an_image_written_during_the_save_call_is_kept(monkeypatch, tmp_path: Path) -> None:
    """Webots may write the PNG at once: the old file goes before the request, not after."""
    import cv2

    import tools.run_webots_pipeline as runner

    videos = _fake_video_writers(monkeypatch, runner)
    overlays = runner.OverlayRecorder(tmp_path / "take_views.mkv")

    def save_now(directory: str) -> list[str]:
        cv2.imwrite(f"{directory}/hud.png", np.full((2, 2, 3), 7, np.uint8))
        return ["hud"]

    overlays.request(save_now, 0.0)
    overlays.advance(0.0)
    overlays.collect(0.01)
    overlays.advance(0.01)
    overlays.close()

    assert videos["take_views_hud.mkv"] == [7]


def test_an_image_webots_never_writes_does_not_stop_its_video(monkeypatch, tmp_path: Path) -> None:
    import cv2

    import tools.run_webots_pipeline as runner

    videos = _fake_video_writers(monkeypatch, runner)
    overlays = runner.OverlayRecorder(tmp_path / "take_views.mkv")
    overlays.request(lambda directory: ["hud"], 0.0)
    cv2.imwrite(str(overlays.directory / "hud.png"), np.full((2, 2, 3), 1, np.uint8))
    overlays.collect(0.01)
    overlays.request(lambda directory: ["hud"], 0.1)  # never answered
    for tick in range(1, 130):
        overlays.collect(tick * 0.01)
        overlays.advance(tick * 0.01)
    overlays.close()

    # Held at 0.1 s while waiting, then resumed after GIVE_UP_S with the last image.
    assert len(videos["take_views_hud.mkv"]) == round(1.29 * 25) + 1


def test_the_adapter_asks_webots_to_save_only_the_displays_it_has() -> None:
    from avnav.adapters.webots_adapter import WebotsAdapter

    class _Display:
        def __init__(self) -> None:
            self.calls = []

        def getWidth(self) -> int:
            return 320

        def getHeight(self) -> int:
            return 160

        def imageCopy(self, *args):
            self.calls.append(("imageCopy", args))
            return 7

        def imageSave(self, image, filename) -> None:
            self.calls.append(("imageSave", (image, filename)))

        def imageDelete(self, image) -> None:
            self.calls.append(("imageDelete", (image,)))

    adapter = WebotsAdapter()
    assert adapter.save_overlays("/tmp/x") == []

    adapter._hud = _Display()
    assert adapter.save_overlays("/tmp/x") == ["hud"]
    assert adapter._hud.calls == [
        ("imageCopy", (0, 0, 320, 160)),
        ("imageSave", (7, "/tmp/x/hud.png")),
        ("imageDelete", (7,)),
    ]


def test_debug_bundle_saves_aligned_fresh_semantic_evidence(tmp_path: Path) -> None:
    """A debug capture keeps inputs, both A-side results and the applied command together."""
    camera = CameraIntrinsics(
        fx=120.0,
        fy=120.0,
        cx=80.0,
        cy=40.0,
        height_m=1.2,
        pitch_rad=0.2,
        forward_offset_m=1.0,
    )
    frame = SensorFrame(
        frame_id=40,
        timestamp=0.4,
        rgb=np.zeros((80, 160, 3), dtype=np.uint8),
        speed=1.5,
        camera=camera,
    )
    pipeline = Pipeline()
    pipeline.last_segmentation = np.zeros((80, 160), dtype=np.uint8)
    pipeline.last_perception = PerceptionResult(
        frame_id=40,
        timestamp=0.4,
        lane=LaneResult(lateral_offset=0.0, heading_error=0.0, valid=False),
    )
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW,
        target_speed=8.0,
        reason="default_cruise",
    )
    pipeline.semantic_refreshed = True
    command = ControlCommand(steering=0.0, throttle=0.0, brake=1.0)

    frame_dir = _save_debug_bundle(tmp_path, frame, pipeline, command)

    assert frame_dir.name == "frame_000040"
    assert (frame_dir / "rgb.png").is_file()
    assert (frame_dir / "semantic_mask.png").is_file()
    assert (frame_dir / "semantic_mask.npy").is_file()
    assert (frame_dir / "lane_geometry.png").is_file()
    payload = json.loads((frame_dir / "telemetry.json").read_text(encoding="utf-8"))
    assert payload["frame_id"] == 40
    assert payload["semantic_fresh"] is True
    assert payload["command"]["control_state"] == "lane_lost_stop"
    assert payload["learned_lane"]["valid"] is False
    assert payload["classical_lane"]["valid"] is False


# --- Assignment 2 modules: loading, telemetry and status -------------------------------


def _perceived_pipeline(**modules) -> Pipeline:
    pipeline = Pipeline(**modules)
    pipeline.last_perception = PerceptionResult(
        frame_id=30,
        timestamp=0.3,
        lane=LaneResult(lateral_offset=0.12, heading_error=-0.03, confidence=0.9, valid=True),
        signs=[
            TrafficSign(cls=SignClass.STOP, bbox=(1.0, 2.0, 3.0, 4.0), score=0.9, distance_m=9.6)
        ],
        safety=SafetyState(level=SafetyLevel.CLEAR),
    )
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.STOP, target_speed=0.0, reason="stop_sign_approach"
    )
    return pipeline


def _frame_at(timestamp: float) -> SensorFrame:
    return SensorFrame(
        frame_id=30, timestamp=timestamp, rgb=np.zeros((4, 4, 3), np.uint8), speed=4.2
    )


def test_the_occlusion_tracker_loads_as_a_tracker_plug_in() -> None:
    from avnav.core.perception.tracker import OcclusionTracker

    assert isinstance(
        load_module_class("avnav.core.perception.tracker:OcclusionTracker"), OcclusionTracker
    )


def test_a_module_is_built_from_its_import_path() -> None:
    """Members load their own class by name; nothing here has to know it in advance."""
    from avnav.core.control.pid_controller import PIDController

    assert isinstance(
        load_module_class("avnav.core.control.pid_controller:PIDController"), PIDController
    )


def test_member_c_checkpoints_build_the_learned_sign_stack(tmp_path: Path) -> None:
    """The live runner must use requested models without loading them during CI."""
    detector_weights = tmp_path / "detector.pt"
    classifier_weights = tmp_path / "classifier.pt"
    detector_weights.touch()
    classifier_weights.touch()

    recogniser = build_sign_recogniser(detector_weights, classifier_weights)

    assert recogniser.weights == detector_weights
    assert recogniser.learned_detector.weights == detector_weights
    assert recogniser.speed_limit_classifier.weights == classifier_weights


def test_member_c_traffic_light_checkpoint_is_checked_before_webots(tmp_path: Path) -> None:
    weights = tmp_path / "traffic_light.pt"
    with pytest.raises(ValueError, match="traffic-light classifier weights"):
        build_traffic_light_classifier(weights)

    weights.touch()
    classifier = build_traffic_light_classifier(weights)

    assert classifier is not None
    assert classifier.weights == weights


def test_demo_cruise_override_is_explicit_and_bounded() -> None:
    """The ordinary runner stays at 8 m/s unless a safe demo value is requested."""
    assert build_demo_speed_planner(None) is None
    planner = build_demo_speed_planner(15.0)
    assert planner is not None
    assert planner.default_cruise == 15.0


@pytest.mark.parametrize("value", [2.9, 15.1, float("inf"), float("nan")])
def test_demo_cruise_override_rejects_values_outside_the_adapter_envelope(value: float) -> None:
    with pytest.raises(ValueError, match="demo-cruise-mps"):
        build_demo_speed_planner(value)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("avnav.core.control.pid_controller", "package.module:ClassName"),
        (":PIDController", "package.module:ClassName"),
        ("avnav.core.navigation.not_merged_yet:Rule", "branch"),
        ("avnav.core.control.pid_controller:NoSuchClass", "no class"),
    ],
)
def test_a_bad_module_path_says_what_is_wrong(spec: str, message: str) -> None:
    """A typo or an unmerged branch must fail with a reason, not a traceback."""
    with pytest.raises(ValueError, match=message):
        load_module_class(spec)


def test_telemetry_leaves_columns_of_unloaded_modules_empty() -> None:
    """A run without a module must not log values that look like it was running."""
    pipeline = _perceived_pipeline()
    command = ControlCommand(steering=0.01, throttle=0.0, brake=0.6)

    row = telemetry_row(_frame_at(0.3), pipeline, command)

    assert tuple(row) == TELEMETRY_FIELDS
    assert row["lane_offset_m"] == "0.1200"
    assert row["signs"] == "stop@9.6m"
    assert row["reason"] == "stop_sign_approach"
    assert row["brake"] == "0.6000"
    for column in (
        "stop_phase",
        "stop_must_stop",
        "ego_valid",
        "ego_dx_m",
        "map_chain",
        "map_mismatch",
        "map_valid",
    ):
        assert row[column] == ""


def test_telemetry_records_a_numeric_speed_limit() -> None:
    """Webots evidence must distinguish a generic panel from a readable value."""
    pipeline = _perceived_pipeline()
    pipeline.last_perception.signs = [
        TrafficSign(
            cls=SignClass.SPEED_LIMIT,
            bbox=(1.0, 2.0, 19.0, 22.0),
            score=0.9,
            value=45.0,
            distance_m=12.3,
        )
    ]

    row = telemetry_row(_frame_at(0.3), pipeline, ControlCommand(0.0, 0.0, 1.0))

    assert row["signs"] == "speed_limit:45kmh@12.3m"


def test_telemetry_records_traffic_light_colour_distance_and_rule() -> None:
    pipeline = _perceived_pipeline()
    pipeline.last_traffic_lights = [
        TrafficLightReading(
            bbox=(10.0, 20.0, 20.0, 40.0),
            detector_score=0.9,
            colour=TrafficLightColourPrediction("red", 0.95, (0.02, 0.03, 0.95)),
            distance_m=8.4,
        )
    ]
    pipeline.last_red_light_directive = type(
        "Directive",
        (),
        {"reason": "red_light_approach", "must_stop": False, "target_speed_mps": 2.0},
    )()

    row = telemetry_row(_frame_at(0.3), pipeline, ControlCommand(0.0, 0.0, 1.0))

    assert row["traffic_lights"] == "red:0.95@8.4m"
    assert row["red_light_rule"] == "red_light_approach"


def test_telemetry_reports_an_abstained_light_as_unknown() -> None:
    from types import SimpleNamespace

    pipeline = _perceived_pipeline()
    pipeline.red_light_rule = SimpleNamespace(observation_status="unknown")
    pipeline.last_traffic_lights = [
        TrafficLightReading(
            bbox=(625.2, 32.8, 639.9, 128.2),
            detector_score=0.9,
            colour=TrafficLightColourPrediction("green", 0.99, (0.005, 0.99, 0.005)),
            distance_m=4.6,
        )
    ]

    row = telemetry_row(_frame_at(0.3), pipeline, ControlCommand(0.0, 0.0, 1.0))

    assert row["traffic_lights"] == "unknown@4.6m"


@pytest.mark.parametrize(
    ("reason", "status", "detail"),
    [
        ("red_light_approach", "APPROACHING RED LIGHT", "red signal ahead"),
        ("red_light_hold", "RED LIGHT: STOP", "waiting for green"),
    ],
)
def test_hud_explains_red_light_control(reason: str, status: str, detail: str) -> None:
    pipeline = _perceived_pipeline()
    pipeline.last_decision = NavigationDecision(DrivingMode.STOP, 0.0, reason)

    reading = hud_reading(pipeline, 0.0, ControlCommand(0.0, 0.0, 1.0))

    assert (reading.status, reading.detail) == (status, detail)


def test_hud_says_when_the_held_light_is_not_visible() -> None:
    from types import SimpleNamespace

    pipeline = _perceived_pipeline()
    pipeline.red_light_rule = SimpleNamespace(observation_status="unknown")
    pipeline.last_decision = NavigationDecision(DrivingMode.STOP, 0.0, "red_light_hold")

    reading = hud_reading(pipeline, 0.0, ControlCommand(0.0, 0.0, 1.0))

    assert (reading.status, reading.detail) == ("RED LIGHT: STOP", "light not visible")


def test_telemetry_records_the_loaded_modules() -> None:
    """Stop directive, ego-motion and the shadow map each fill their own columns."""
    from enum import Enum

    from avnav.core.common import EgoMotion

    class _Phase(Enum):
        APPROACH = "approach"

    class _Directive:
        phase = _Phase.APPROACH
        must_stop = True
        reason = "stop_sign_approach"

    class _Path:
        valid = False
        points = ((2.5, 0.1), (7.0, 0.2))

    class _MapPosition:
        chain = "chain(8-17)"
        distance_m = 42.125
        expected_intersection = "17"
        completed_crossings = 1
        valid = False
        mismatch = True
        reason = "map_mismatch"

    pipeline = _perceived_pipeline()
    pipeline.last_stop_directive = _Directive()
    pipeline.last_ego_motion = EgoMotion(0.29, 0.3, 0.042, 0.0, 0.001, valid=True)
    pipeline.last_lane_path = _Path()
    pipeline.last_map_position = _MapPosition()

    row = telemetry_row(_frame_at(0.3), pipeline, ControlCommand(0.0, 0.0, 1.0))

    assert (row["stop_phase"], row["stop_must_stop"], row["stop_reason"]) == (
        "approach",
        1,
        "stop_sign_approach",
    )
    assert (row["ego_valid"], row["ego_dx_m"]) == (1, "0.0420")
    assert (row["map_valid"], row["map_points"], row["map_nearest_m"]) == (0, 2, "2.50")
    assert (
        row["map_chain"],
        row["map_distance_m"],
        row["map_expected_intersection"],
        row["map_crossings_completed"],
        row["map_position_valid"],
        row["map_mismatch"],
        row["map_position_reason"],
    ) == ("chain(8-17)", "42.125", "17", 1, 0, 1, "map_mismatch")


def test_telemetry_records_how_old_the_perception_in_use_is() -> None:
    pipeline = _perceived_pipeline()
    assert (
        telemetry_row(_frame_at(0.3), pipeline, ControlCommand(0.0, 0.0, 1.0))["perception_age_s"]
        == ""
    )

    pipeline.last_perception_age_s = 0.17
    row = telemetry_row(_frame_at(0.3), pipeline, ControlCommand(0.0, 0.0, 1.0))

    assert row["perception_age_s"] == "0.170"


@pytest.mark.parametrize(
    ("timestamp", "drawn_at", "refreshed", "due"),
    [
        (0.0, None, False, True),  # Nothing drawn yet.
        (0.05, 0.0, False, False),
        (0.05, 0.0, True, True),  # A new perception result is always shown.
        (0.3, 0.2, False, True),  # 0.3 - 0.2 is just under 0.1 in floating point.
        (0.1, 4.0, False, True),  # The clock went back.
    ],
)
def test_windows_redraw_at_their_own_rate_and_on_new_results(
    timestamp: float, drawn_at: float | None, refreshed: bool, due: bool
) -> None:
    assert _window_due(timestamp, drawn_at, 0.1, refreshed) is due


def test_map_nearest_ignores_points_behind_the_vehicle() -> None:
    """Coverage is about the road ahead; the map's own figure wins when it has one."""

    class _Path:
        valid = True
        points = ((-0.6, 0.0), (1.4, 0.1), (6.0, 0.2))

    class _ReportingPath(_Path):
        nearest_forward_m = 1.2

    pipeline = _perceived_pipeline()
    pipeline.last_lane_path = _Path()
    row = telemetry_row(_frame_at(0.3), pipeline, ControlCommand(0.0, 0.0, 1.0))
    assert row["map_nearest_m"] == "1.40"

    pipeline.last_lane_path = _ReportingPath()
    row = telemetry_row(_frame_at(0.3), pipeline, ControlCommand(0.0, 0.0, 1.0))
    assert row["map_nearest_m"] == "1.20"


def test_status_line_reports_a_loaded_stop_rule() -> None:
    """The live line names the rule's state only when a rule is loaded."""

    class _Rule:
        def reset(self) -> None:
            pass

        def update(self, signs, **kwargs):
            raise AssertionError("not called in this test")

    class _Directive:
        must_stop = True
        reason = "stop_sign_hold"

    pipeline = _perceived_pipeline(stop_rule=_Rule())
    pipeline.last_stop_directive = _Directive()
    command = ControlCommand(steering=0.0, throttle=0.0, brake=1.0)

    assert "stop_rule=stop_sign_hold" in _status_line(pipeline, speed=0.0, command=command)
    assert "stop_rule=" not in _status_line(_perceived_pipeline(), speed=0.0, command=command)


# --- Speedometer overlay ------------------------------------------------------------


def test_the_overlay_shows_the_core_speed_target_and_the_planners_confirmed_limit() -> None:
    """A sign in view is not a limit until the planner has confirmed it."""
    pipeline = _perceived_pipeline()
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW, target_speed=8.0, reason="default_cruise"
    )
    pipeline.last_perception.signs = [
        TrafficSign(cls=SignClass.SPEED_LIMIT, bbox=(1, 2, 3, 4), score=0.9, value=45.0),
    ]
    command = ControlCommand(0.0, 0.2, 0.0)

    unconfirmed = hud_reading(pipeline, 7.5, command)
    pipeline.speed_planner.active_speed_limit_kmh = 45.0
    confirmed = hud_reading(pipeline, 7.5, command)

    assert (unconfirmed.speed_mps, unconfirmed.target_mps, unconfirmed.limit_kmh) == (
        7.5,
        8.0,
        None,
    )
    assert confirmed.limit_kmh == 45.0
    assert (confirmed.status, confirmed.tone) == ("LANE FOLLOW", "normal")


def test_a_planner_without_a_remembered_limit_shows_none() -> None:
    class _Planner:
        def plan(self, safety, signs, **kwargs):
            raise AssertionError("not called")

    pipeline = _perceived_pipeline(speed_planner=_Planner())

    assert hud_reading(pipeline, 5.0, ControlCommand(0.0, 0.0, 0.0)).limit_kmh is None


def test_the_overlay_status_puts_lane_loss_first_then_the_stop_sign() -> None:
    from enum import Enum

    class _Phase(Enum):
        APPROACH = "approach"

    class _Directive:
        phase = _Phase.APPROACH
        must_stop = True
        reason = "stop_sign_approach"

    pipeline = _perceived_pipeline()
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.SLOW, target_speed=2.0, reason="stop_sign_approach"
    )
    pipeline.last_stop_directive = _Directive()
    cruising = ControlCommand(0.0, 0.1, 0.0)
    assert hud_reading(pipeline, 4.0, cruising).status == "APPROACHING STOP"

    pipeline.last_perception.lane = LaneResult(lateral_offset=0.0, heading_error=0.0)
    lost = hud_reading(pipeline, 4.0, ControlCommand(0.0, 0.0, 1.0))
    assert (lost.status, lost.tone) == ("LANE LOST: STOP", "alert")


def test_the_overlay_reports_an_obstacle_slow_down_as_a_caution() -> None:
    pipeline = _perceived_pipeline()
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.SLOW, target_speed=3.0, reason="safety_slow_down"
    )
    pipeline.last_perception.safety = SafetyState(level=SafetyLevel.SLOW_DOWN)

    reading = hud_reading(pipeline, 3.0, ControlCommand(0.0, 0.0, 0.0))

    assert (reading.status, reading.tone) == ("OBSTACLE: SLOW", "caution")


def _stop_rule_in(phase_value: str):
    from enum import Enum

    class _Phase(Enum):
        APPROACH = "approach"
        HOLD = "hold"

    class _Directive:
        phase = _Phase(phase_value)
        must_stop = phase_value == "hold"
        reason = f"stop_sign_{phase_value}"

    return _Directive()


@pytest.mark.parametrize("phase", ["approach", "hold"])
def test_an_obstacle_stop_outranks_the_stop_sign_on_the_overlay(phase: str) -> None:
    """The planner stops for the obstacle first (reason safety_stop), so the overlay must too."""
    pipeline = _perceived_pipeline()
    pipeline.last_stop_directive = _stop_rule_in(phase)
    pipeline.last_perception.safety = SafetyState(level=SafetyLevel.STOP)
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.STOP, target_speed=0.0, reason="safety_stop"
    )

    reading = hud_reading(pipeline, 2.0, ControlCommand(0.0, 0.0, 1.0))

    assert (reading.status, reading.tone) == ("OBSTACLE: STOP", "alert")


@pytest.mark.parametrize(
    ("reason", "status"),
    [("safety_slow_down", "OBSTACLE: SLOW"), ("stop_sign_approach", "APPROACHING STOP")],
)
def test_the_cap_that_bound_the_target_names_the_status(reason: str, status: str) -> None:
    """Approaching a STOP sign behind a slower obstacle: the planner's reason says which won."""
    pipeline = _perceived_pipeline()
    pipeline.last_stop_directive = _stop_rule_in("approach")
    pipeline.last_perception.safety = SafetyState(level=SafetyLevel.SLOW_DOWN)
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.SLOW, target_speed=2.0, reason=reason
    )

    assert hud_reading(pipeline, 3.0, ControlCommand(0.0, 0.1, 0.0)).status == status


def test_a_binding_speed_limit_is_shown_while_approaching_a_stop() -> None:
    """The STOP rule is in APPROACH, but the 45 km/h limit is the lower cap the planner chose."""
    pipeline = _perceived_pipeline()
    pipeline.last_stop_directive = _stop_rule_in("approach")
    pipeline.speed_planner.active_speed_limit_kmh = 45.0
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW, target_speed=12.5, reason="sign_speed_limit_45"
    )

    reading = hud_reading(pipeline, 12.0, ControlCommand(0.0, 0.1, 0.0))

    assert (reading.status, reading.tone, reading.limit_kmh) == ("SPEED LIMIT 45", "normal", 45.0)


def test_another_planners_reason_falls_back_to_the_states_most_severe_first() -> None:
    """A reason the overlay does not know: the STOP approach, which ends in a stop, outranks
    an obstacle slow-down, and without it the slow-down shows."""
    pipeline = _perceived_pipeline()
    pipeline.last_perception.safety = SafetyState(level=SafetyLevel.SLOW_DOWN)
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.SLOW, target_speed=2.0, reason="custom_planner_cap"
    )
    command = ControlCommand(0.0, 0.1, 0.0)

    assert hud_reading(pipeline, 3.0, command).status == "OBSTACLE: SLOW"
    pipeline.last_stop_directive = _stop_rule_in("approach")
    assert hud_reading(pipeline, 3.0, command).status == "APPROACHING STOP"


def test_telemetry_separates_the_controller_cap_from_the_planner_target() -> None:
    """A confirmed 45 km/h limit in ``reason`` must not hide the cap that holds the car."""
    pipeline = _perceived_pipeline()
    pipeline.controller.last_target_mps = 10.9
    pipeline.controller.last_speed_cap = "sight"
    command = ControlCommand(steering=0.0, throttle=0.2, brake=0.0)

    row = telemetry_row(_frame_at(0.3), pipeline, command)
    status = _status_line(pipeline, speed=10.8, command=command)

    assert (row["control_target_mps"], row["speed_cap"]) == ("10.900", "sight")
    assert "cap=sight@10.90m/s" in status


def _tracked(track_id: int, cls: ObjectClass) -> TrackedObject:
    return TrackedObject(track_id=track_id, cls=cls, bbox=(10.0, 10.0, 20.0, 30.0), score=0.9)


def _obstacle_in(pipeline: Pipeline, level: SafetyLevel, cls: ObjectClass, distance: float):
    """The safety check triggered by track 7, a ``cls`` ``distance`` metres from the camera."""
    pipeline.last_perception.objects = [_tracked(3, ObjectClass.OBSTACLE), _tracked(7, cls)]
    pipeline.last_perception.safety = SafetyState(
        level=level, trigger_id=7, trigger_distance=distance
    )


@pytest.mark.parametrize(
    ("reason", "level", "cls", "distance", "status", "detail"),
    [
        (
            "safety_stop",
            SafetyLevel.STOP,
            ObjectClass.VEHICLE,
            5.84,
            "OBSTACLE: STOP",
            "vehicle 5.8 m",
        ),
        (
            "safety_slow_down",
            SafetyLevel.SLOW_DOWN,
            ObjectClass.PEDESTRIAN,
            12.4,
            "OBSTACLE: SLOW",
            "pedestrian 12 m",
        ),
    ],
)
def test_the_overlay_names_the_obstacle_and_how_far_it_is(
    reason: str, level: SafetyLevel, cls: ObjectClass, distance: float, status: str, detail: str
) -> None:
    """The trigger is the object track 7, not the cone (track 3) also in view."""
    pipeline = _perceived_pipeline()
    _obstacle_in(pipeline, level, cls, distance)
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.STOP if level == SafetyLevel.STOP else DrivingMode.SLOW,
        target_speed=0.0,
        reason=reason,
    )

    reading = hud_reading(pipeline, 2.0, ControlCommand(0.0, 0.0, 1.0))

    assert (reading.status, reading.detail) == (status, detail)


def test_the_obstacle_distance_is_from_the_bumper_once_the_pipeline_knows_it() -> None:
    """#44's ``front_bumper_m`` is 3.68 m ahead of the rear axle and the camera 1.72 m: the
    bumper is 1.96 m ahead of the camera, so 5.8 m from the camera is 3.8 m from the bumper."""
    pipeline = _perceived_pipeline()
    _obstacle_in(pipeline, SafetyLevel.STOP, ObjectClass.VEHICLE, 5.8)
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.STOP, target_speed=0.0, reason="safety_stop"
    )
    camera = CameraIntrinsics(
        fx=585.8, fy=585.8, cx=320.0, cy=160.0, height_m=1.78, pitch_rad=0.0, forward_offset_m=1.72
    )
    stopped = ControlCommand(0.0, 0.0, 1.0)

    assert hud_reading(pipeline, 0.0, stopped, camera).detail == "vehicle 5.8 m"
    pipeline.front_bumper_m = 3.68
    assert hud_reading(pipeline, 0.0, stopped, camera).detail == "vehicle 3.8 m"
    assert hud_reading(pipeline, 0.0, stopped).detail == "vehicle 5.8 m"  # No camera.


def test_a_trigger_no_longer_tracked_is_an_object_and_no_trigger_says_nothing() -> None:
    pipeline = _perceived_pipeline()
    pipeline.last_perception.safety = SafetyState(
        level=SafetyLevel.STOP, trigger_id=99, trigger_distance=4.0
    )
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.STOP, target_speed=0.0, reason="safety_stop"
    )
    stopped = ControlCommand(0.0, 0.0, 1.0)

    assert hud_reading(pipeline, 0.0, stopped).detail == "object 4.0 m"
    pipeline.last_perception.safety = SafetyState(level=SafetyLevel.STOP)
    assert hud_reading(pipeline, 0.0, stopped).detail == ""


@pytest.mark.parametrize(
    ("phase", "remaining", "detail"),
    [
        ("approach", None, "STOP sign ahead"),
        ("hold", 2.04, "STOP: 2.0 s left"),
        # The hold has run, but it ends only once the obstacle check is clear.
        ("hold", 0.0, "road not clear yet"),
    ],
)
def test_the_overlay_says_where_the_stop_rule_is(
    phase: str, remaining: float | None, detail: str
) -> None:
    pipeline = _perceived_pipeline()
    pipeline.last_stop_directive = _stop_rule_in(phase)
    pipeline.last_stop_directive.hold_remaining_s = remaining
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.STOP, target_speed=0.0, reason=f"stop_sign_{phase}"
    )

    assert hud_reading(pipeline, 0.0, ControlCommand(0.0, 0.0, 1.0)).detail == detail


def _route_following() -> PIDController:
    """A controller that steers on a navigator's route: pure pursuit needs the geometry."""
    return PIDController(wheelbase_m=2.995, max_steering_rad=0.5)


class _Navigator:
    """A navigator as the overlay sees it: crossing or not, and a junction ahead or not."""

    def __init__(self, turn: str = "left", *, active: bool = True, junction_ahead: bool = False):
        self.active = active
        self.last_junction_ahead = junction_ahead
        self.turn = turn

    def path(self) -> RoutePath:
        # 5 m, then 6 m: 11 m of route left.
        return RoutePath(valid=True, points=((0.0, 0.0), (3.0, 4.0), (3.0, 10.0)), turn=self.turn)


@pytest.mark.parametrize(
    ("turn", "status"),
    [("left", "TURNING LEFT"), ("right", "TURNING RIGHT"), ("straight", "CROSSING STRAIGHT")],
)
def test_a_crossing_shows_the_turn_not_a_lost_lane(turn: str, status: str) -> None:
    """The lane is invalid through the intersection by design while the route steers."""
    pipeline = _perceived_pipeline(controller=_route_following())
    pipeline.navigator = _Navigator(turn)
    pipeline.last_perception.lane = LaneResult(lateral_offset=0.0, heading_error=0.0)
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW, target_speed=3.0, reason="default_cruise"
    )

    reading = hud_reading(pipeline, 3.0, ControlCommand(0.2, 0.1, 0.0))

    assert (reading.status, reading.tone, reading.detail) == (
        status,
        "normal",
        "11 m of route left",
    )


def test_an_obstacle_stop_during_a_crossing_outranks_the_turn() -> None:
    pipeline = _perceived_pipeline(controller=_route_following())
    pipeline.navigator = _Navigator("left")
    _obstacle_in(pipeline, SafetyLevel.STOP, ObjectClass.OBSTACLE, 6.5)
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.STOP, target_speed=0.0, reason="safety_stop"
    )

    reading = hud_reading(pipeline, 0.0, ControlCommand(0.0, 0.0, 1.0))

    assert (reading.status, reading.detail) == ("OBSTACLE: STOP", "obstacle 6.5 m")


@pytest.mark.parametrize("crossing_active", [False, True])
def test_a_map_mismatch_stop_is_named_even_during_a_crossing(crossing_active: bool) -> None:
    pipeline = _perceived_pipeline(controller=_route_following())
    if crossing_active:
        pipeline.navigator = _Navigator("straight")
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.STOP, target_speed=0.0, reason="map_mismatch"
    )

    reading = hud_reading(pipeline, 0.0, ControlCommand(0.0, 0.0, 1.0))

    assert (reading.status, reading.tone, reading.detail) == (
        "MAP MISMATCH: STOP",
        "alert",
        "",
    )


def test_stopped_where_a_crossing_can_start_reads_as_waiting_at_the_junction() -> None:
    pipeline = _perceived_pipeline()
    pipeline.navigator = _Navigator(active=False, junction_ahead=True)
    pipeline.last_perception.lane = LaneResult(lateral_offset=0.0, heading_error=0.0)
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW, target_speed=8.0, reason="default_cruise"
    )
    braking = ControlCommand(0.0, 0.0, 1.0)

    at_junction = hud_reading(pipeline, 0.0, braking)
    pipeline.last_stop_directive = _stop_rule_in("approach")
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.SLOW, target_speed=1.0, reason="stop_sign_approach"
    )
    at_the_stop_line = hud_reading(pipeline, 0.0, braking)
    pipeline.navigator.last_junction_ahead = False
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW, target_speed=8.0, reason="default_cruise"
    )
    lost = hud_reading(pipeline, 0.0, braking)

    assert (at_junction.status, at_junction.tone, at_junction.detail) == (
        "AT JUNCTION",
        "caution",
        "waiting to cross",
    )
    assert (at_the_stop_line.status, at_the_stop_line.detail) == ("AT JUNCTION", "STOP sign ahead")
    assert (lost.status, lost.tone, lost.detail) == ("LANE LOST: STOP", "alert", "")


def test_lane_loss_keeps_the_status_and_names_the_stop_sign_or_obstacle_under_it() -> None:
    """Approaching the city's STOP line the lane ends: the controller brakes for the lost
    lane, so the status says so, and the second line still says what is ahead."""
    pipeline = _perceived_pipeline()
    pipeline.last_perception.lane = LaneResult(lateral_offset=0.0, heading_error=0.0)
    pipeline.last_stop_directive = _stop_rule_in("approach")
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.SLOW, target_speed=3.0, reason="stop_sign_approach"
    )

    grace = hud_reading(pipeline, 4.0, ControlCommand(0.0, 0.0, 0.4))
    _obstacle_in(pipeline, SafetyLevel.SLOW_DOWN, ObjectClass.VEHICLE, 12.0)
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.SLOW, target_speed=3.0, reason="safety_slow_down"
    )
    stopped = hud_reading(pipeline, 0.0, ControlCommand(0.0, 0.0, 1.0))
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW, target_speed=8.0, reason="default_cruise"
    )
    plain = hud_reading(pipeline, 0.0, ControlCommand(0.0, 0.0, 1.0))

    assert (grace.status, grace.detail) == ("LANE LOST", "STOP sign ahead")
    assert (stopped.status, stopped.detail) == ("LANE LOST: STOP", "vehicle 12 m")
    assert (plain.status, plain.detail) == ("LANE LOST: STOP", "")


@pytest.mark.parametrize(
    ("command", "status"),
    [
        (ControlCommand(0.0, 0.0, 0.4), "LANE LOST"),
        (ControlCommand(0.0, 0.0, 1.0), "LANE LOST: STOP"),
    ],
)
def test_a_crossing_the_controller_does_not_follow_is_no_turn(
    command: ControlCommand, status: str
) -> None:
    """The navigator is crossing, but a PID without the vehicle geometry ignores routes
    (``follows_route`` is false), so the car keeps to its lost lane and brakes: no turn."""
    pipeline = _perceived_pipeline()
    pipeline.navigator = _Navigator("left")
    pipeline.last_perception.lane = LaneResult(lateral_offset=0.0, heading_error=0.0)
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW, target_speed=3.0, reason="default_cruise"
    )

    assert pipeline.followed_route() is None
    assert hud_reading(pipeline, 3.0, command).status == status


def test_a_route_too_short_to_steer_on_is_no_turn() -> None:
    pipeline = _perceived_pipeline(controller=_route_following())
    navigator = _Navigator("left")
    navigator.path = lambda: RoutePath(valid=True, points=((0.0, 0.0),), turn="left")
    pipeline.navigator = navigator
    pipeline.last_perception.lane = LaneResult(lateral_offset=0.0, heading_error=0.0)
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW, target_speed=3.0, reason="default_cruise"
    )

    assert hud_reading(pipeline, 3.0, ControlCommand(0.0, 0.0, 0.4)).status == "LANE LOST"


def test_a_car_still_braking_at_a_junction_is_not_waiting_yet() -> None:
    """The navigator sees the junction as soon as the lane ends, and the controller brakes
    in full for the lost lane at once: the car waits only once it has stopped."""
    pipeline = _perceived_pipeline()
    pipeline.navigator = _Navigator(active=False, junction_ahead=True)
    pipeline.last_perception.lane = LaneResult(lateral_offset=0.0, heading_error=0.0)
    pipeline.last_stop_directive = _stop_rule_in("approach")
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.SLOW, target_speed=3.0, reason="stop_sign_approach"
    )
    braking = ControlCommand(0.0, 0.0, 1.0)

    moving = hud_reading(pipeline, 5.0, braking)
    creeping = hud_reading(pipeline, 0.15, braking)
    rolling_back = hud_reading(pipeline, -0.3, braking)
    stopped = hud_reading(pipeline, 0.05, braking)

    assert (moving.status, moving.detail) == ("LANE LOST: STOP", "STOP sign ahead")
    assert creeping.status == rolling_back.status == "LANE LOST: STOP"
    assert (stopped.status, stopped.detail) == ("AT JUNCTION", "STOP sign ahead")


def test_an_overtake_reads_as_overtaking() -> None:
    """The overtaker's route is followed as a navigator's is, but it is not a crossing."""
    pipeline = _perceived_pipeline(controller=_route_following())
    pipeline.overtaker = _Navigator("overtake")
    pipeline.last_decision = NavigationDecision(
        mode=DrivingMode.LANE_FOLLOW, target_speed=3.0, reason="default_cruise"
    )

    reading = hud_reading(pipeline, 3.0, ControlCommand(0.1, 0.1, 0.0))

    assert (reading.status, reading.detail) == ("OVERTAKING", "11 m of route left")


def test_the_detection_window_boxes_the_detectors_traffic_lights() -> None:
    from types import SimpleNamespace

    from avnav.core.perception.yolo_detector import SideDetection
    from tools.run_webots_pipeline import _LIGHT_COLOUR_BGR, _overlay_view

    pipeline = _perceived_pipeline()
    pipeline.detector = SimpleNamespace(
        last_traffic_lights=[SideDetection("traffic_light", (100.0, 110.0, 120.0, 150.0), 0.9)]
    )

    view = _overlay_view(np.zeros((200, 300, 3), np.uint8), pipeline)

    assert tuple(view[130, 100]) == _LIGHT_COLOUR_BGR  # the box's left edge, in BGR
    assert tuple(view[130, 110]) == (0, 0, 0)  # inside it stays as it was


def test_a_detector_without_traffic_lights_draws_none() -> None:
    """The default detector has no ``last_traffic_lights``; the window is drawn as before."""
    from types import SimpleNamespace

    from tools.run_webots_pipeline import _overlay_view

    pipeline = _perceived_pipeline()
    before = _overlay_view(np.zeros((200, 300, 3), np.uint8), pipeline)
    pipeline.detector = SimpleNamespace()

    after = _overlay_view(np.zeros((200, 300, 3), np.uint8), pipeline)

    assert np.array_equal(before, after)
