"""Quick check of SignRecogniser on a recorded Webots RGB frame."""

from pathlib import Path

import cv2

from avnav.core.perception.sign_recogniser import SignRecogniser

IMAGE_PATH = Path("tests/data/recordings/01_left_bend_clear/rgb/000020.png")


def main() -> None:
    bgr = cv2.imread(str(IMAGE_PATH))

    if bgr is None:
        raise FileNotFoundError(f"Could not read {IMAGE_PATH}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    recogniser = SignRecogniser(
        speed_limit_value_kmh=72.42,
        min_area=20.0,
    )

    detections = recogniser.recognise(rgb)

    print(f"Image: {IMAGE_PATH}")
    print(f"Number of detections: {len(detections)}")

    for index, detection in enumerate(detections, start=1):
        print(
            f"{index}: "
            f"class={detection.cls.value}, "
            f"bbox={detection.bbox}, "
            f"score={detection.score:.3f}, "
            f"value={detection.value}, "
            f"distance_m={detection.distance_m}"
        )


if __name__ == "__main__":
    main()
