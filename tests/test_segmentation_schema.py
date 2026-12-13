"""The segmentation schema, and its agreement with the world file.

The palette translates Webots recognition colours into our class indices. Those colours
live in the world file and in the PROTOs, so the two can drift apart silently: a colour
changed in the world would keep decoding to whatever it used to mean. These tests pin
the schema and check the mapping against the world it describes.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from avnav.adapters.webots_adapter import SEGMENTATION_PALETTE, decode_segmentation_mask
from avnav.core.common import SegmentationClass

WORLD = Path(__file__).resolve().parent.parent / "worlds" / "avnav_baseline.wbt"


def _bgra(pixels: list[tuple[int, int, int]]) -> bytes:
    """Pack RGB triples into the BGRA byte layout Webots hands back."""
    return b"".join(bytes([b, g, r, 255]) for r, g, b in pixels)


def test_road_and_lane_lines_are_separate_classes() -> None:
    """Lane markings must be their own class, not texture inside the road region.

    Mask-based lane extraction depends on this. Webots labels them apart, and the schema
    has to preserve that or workstream A loses its input.
    """
    assert SegmentationClass.ROAD != SegmentationClass.LANE_LINE
    assert SegmentationClass.ROAD in SEGMENTATION_PALETTE.values()
    assert SegmentationClass.LANE_LINE in SEGMENTATION_PALETTE.values()


def test_palette_colours_decode_to_their_own_class() -> None:
    """Every palette entry round-trips through the decoder."""
    colours = list(SEGMENTATION_PALETTE)
    mask = decode_segmentation_mask(_bgra(colours), len(colours), 1)

    for i, colour in enumerate(colours):
        assert mask[0, i] == SEGMENTATION_PALETTE[colour]


def test_an_unlisted_colour_becomes_background() -> None:
    """Anything not in the palette is background, not the nearest arbitrary class."""
    mask = decode_segmentation_mask(_bgra([(200, 0, 200)]), 1, 1)
    assert mask[0, 0] == SegmentationClass.BACKGROUND


def test_a_slightly_shaded_colour_still_decodes() -> None:
    """Antialiasing shifts pixels off their nominal colour; edges must survive it."""
    mask = decode_segmentation_mask(_bgra([(57, 45, 55)]), 1, 1)
    assert mask[0, 0] == SegmentationClass.ROAD


def test_mask_is_uint8_and_correctly_shaped() -> None:
    """The mask matches what Segmenter.segment is documented to return."""
    mask = decode_segmentation_mask(_bgra([(51, 51, 51)] * 6), 3, 2)
    assert mask.shape == (2, 3)
    assert mask.dtype == np.uint8


def test_the_lead_car_in_the_world_decodes_as_a_vehicle() -> None:
    """The lead car's colour in the world file must actually decode to VEHICLE.

    This is the drift the palette is exposed to: change `color` in the world and the
    decoder keeps mapping the old value, so vehicles quietly become background in every
    recorded mask.

    The check runs the colour through the decoder rather than comparing dictionary keys,
    because converting a float colour to eight bits may truncate or round. A palette
    written one level off would fail an exact comparison while decoding perfectly well,
    and the property worth protecting is the decoding, not the arithmetic.
    """
    world = WORLD.read_text(encoding="utf-8")
    block = world[world.index("DEF LEAD_CAR") : world.index("DEF PEDESTRIAN")]
    match = re.search(r"color ([\d.]+) ([\d.]+) ([\d.]+)", block)
    assert match, "lead car has no explicit colour, so its segmentation label is undefined"

    rgb = tuple(round(float(v) * 255) for v in match.groups())
    mask = decode_segmentation_mask(_bgra([rgb]), 1, 1)
    assert mask[0, 0] == SegmentationClass.VEHICLE
