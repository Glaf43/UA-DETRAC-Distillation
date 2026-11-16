"""Shared helpers for the UA-DETRAC YOLO baseline."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

DEFAULT_ROOT = r"D:\vehicle_tracking\dataset"
DEFAULT_OUT = r"D:\vehicle_tracking\yolo_detrac"

# UA-DETRAC vehicle types -> YOLO class ids
CLASSES = ["car", "bus", "van", "others"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

IMAGE_DIR = "DETRAC-Images"
ANN_DIRS = {
    "train": "DETRAC-Train-Annotations-XML",
    "test": "DETRAC-Test-Annotations-XML",
}


def find_dir(root: Path, name: str) -> Path:
    """Handle both 'X/' and the double-nested 'X/X/' layout from unzipping."""
    for cand in (root / name / name, root / name):
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"Could not find '{name}' under {root}")


def _box(el: ET.Element) -> tuple[float, float, float, float]:
    return tuple(float(el.get(k)) for k in ("left", "top", "width", "height"))


def parse_sequence(xml_path: str | Path) -> dict:
    """Parse one DETRAC annotation XML.

    Returns:
        name, weather, camera_state,
        ignored: list of (left, top, w, h),
        frames:  {frame_num: [(vehicle_type, left, top, w, h, track_id), ...]}
    Frames with no vehicles may be missing from the XML -> treat as empty.
    """
    root = ET.parse(xml_path).getroot()
    attr = root.find("sequence_attribute")
    attr = attr.attrib if attr is not None else {}

    frames: dict[int, list] = {}
    for frame in root.iterfind("frame"):
        objs = []
        for tgt in frame.iterfind("target_list/target"):
            a = tgt.find("attribute")
            vtype = a.get("vehicle_type", "others") if a is not None else "others"
            objs.append((vtype, *_box(tgt.find("box")), int(tgt.get("id"))))
        frames[int(frame.get("num"))] = objs

    return {
        "name": root.get("name", Path(xml_path).stem),
        "weather": attr.get("sence_weather", "unknown"),  # sic: dataset spells 'sence'
        "camera_state": attr.get("camera_state", "unknown"),
        "ignored": [_box(b) for b in root.iterfind("ignored_region/box")],
        "frames": frames,
    }


def frame_number(img_path: Path) -> int:
    """img00042.jpg -> 42"""
    return int(img_path.stem[3:])
