"""Measured settings, written by the calibration scripts and read by config.py

    * Each calibration script stores what it measured in calibration.json under its own section
    * Sections that depend on the simulator also store a stamp of what they were measured with, so a reader can
      tell when a section is out of date
"""
import json
from pathlib import Path

PATH = Path(__file__).with_name("calibration.json")


def load() -> dict:
    """Every calibrated section, or an empty dict before any script has run"""
    return json.loads(PATH.read_text()) if PATH.exists() else {}


def update(section: str, values: dict) -> None:
    """Replace one section of calibration.json, keeping the others"""
    data = load()
    data[section] = values
    PATH.write_text(json.dumps(data, indent=2) + "\n")


def matches(section: str, stamp: dict) -> bool:
    """Whether a section was measured with exactly this stamp"""
    return load().get(section, {}).get("stamp") == stamp
