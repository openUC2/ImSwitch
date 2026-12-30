"""The numbered stickers on the lenses, read in a picture of the observation camera.

A sticker is an ArUco tag (4x4, 50 numbers) with a black square of 5 mm. Its number is ``tag`` of the lens in
_data/objectives.json; scripts/lens_tag_sheet.py prints them. Each lens has two, left
and right of the glass.
"""
from typing import Dict, List, Optional

import cv2
import numpy as np

TAG_MM = 5.0        # side of the black square
DICTIONARY = cv2.aruco.DICT_4X4_50


def read_tags(picture: np.ndarray) -> List[dict]:
    """Every sticker in a grey or RGB picture: {"tag": its number, "x", "y": its centre, "side"}, in pixels."""
    if picture.ndim == 3:
        picture = cv2.cvtColor(np.ascontiguousarray(picture[..., :3]), cv2.COLOR_RGB2GRAY)
    if picture.dtype != np.uint8:
        picture = cv2.normalize(picture, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    how = cv2.aruco.DetectorParameters()        # tried on pictures of the FRAME's camera, 14 px per mm
    how.adaptiveThreshWinSizeMax, how.adaptiveThreshWinSizeStep = 53, 10
    how.minMarkerPerimeterRate = 0.02
    how.maxErroneousBitsInBorderRate = 0.05     # 1 of the 20 border cells: lettering on a lens was read as number 37
    corners, numbers, _ = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(DICTIONARY), how).detectMarkers(np.ascontiguousarray(picture))
    found = []
    for square, number in zip(corners, [] if numbers is None else numbers.ravel()):
        x, y = square[0].mean(axis=0)
        side = np.linalg.norm(square[0] - np.roll(square[0], 1, axis=0), axis=1).mean()
        found.append({"tag": int(number), "x": float(x), "y": float(y), "side": float(side)})
    return found


def in_beam(tags: List[dict], axis: Optional[tuple], apartMm: float) -> Dict[int, Optional[bool]]:
    """{number: whether that lens is the one in the beam} for the stickers of read_tags. That is the lens nearest to
    the optical axis, if it is nearer than half the way to the next one, ``apartMm`` further. None: the axis is not
    known. axis: its pixel at the sample, and that of a place further along X of the stage, the way the turret goes.
    Only that way counts: the lenses are far below the sample, and the camera, which looks from the side, sees
    the one in the beam up to 20 mm beside the axis across it (FRAME). The stickers are the scale."""
    away = {}
    for number in {tag["tag"] for tag in tags}:
        x, y, side = np.mean([[tag["x"], tag["y"], tag["side"]] for tag in tags if tag["tag"] == number], axis=0)
        if axis is None:
            away[number] = None
            continue
        way = np.subtract(axis[1], axis[0])
        away[number] = abs(np.dot(np.subtract((x, y), axis[0]), way)) / np.linalg.norm(way) / side * TAG_MM
    if axis is None or not away:
        return away
    nearest = min(away, key=away.get)
    return {number: number == nearest and bool(mm < apartMm / 2) for number, mm in away.items()}
