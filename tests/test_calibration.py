"""Checks for how measured settings are stored and read. Run with: python -m pytest -q"""
import json
from autoscaler import calibration, config


def test_update_replaces_one_section_and_keeps_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(calibration, "PATH", tmp_path / "calibration.json")
    calibration.update("slo", {"slo_ttft_s": 1.5})
    calibration.update("sizing", {"max_replicas": 28})
    calibration.update("slo", {"slo_ttft_s": 1.2})
    assert json.loads(calibration.PATH.read_text()) == {"slo": {"slo_ttft_s": 1.2}, "sizing": {"max_replicas": 28}}


def test_calibrated_falls_back_to_the_default_until_a_script_has_run(monkeypatch):
    monkeypatch.setattr(config, "CALIBRATION", {"slo": {"slo_ttft_s": 1.52}})
    assert config.calibrated("slo", "slo_ttft_s", 2.0) == 1.52
    assert config.calibrated("sizing", "max_replicas", 16) == 16


def test_a_section_matches_only_the_stamp_it_was_measured_with(tmp_path, monkeypatch):
    monkeypatch.setattr(calibration, "PATH", tmp_path / "calibration.json")
    stamp = {"code_hash": "3f2a9c01b7de", "slo_ttft_s": 1.52, "max_replicas": 28}
    calibration.update("hpa", {"target": 0.9, "stamp": stamp})
    calibration.update("reward", {"slo_weights": [0.01]})
    assert calibration.matches("hpa", stamp)
    assert not calibration.matches("hpa", {**stamp, "max_replicas": 30})
    assert not calibration.matches("reward", stamp)
