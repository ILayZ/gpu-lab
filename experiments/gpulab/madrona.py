"""Madrona-specific report check remains outside the common controller."""
from pathlib import Path
import tempfile
from experiments.madrona.lium_job import validate_matched_results


def validate_reports(exp, files):
    if exp.name != "madrona-escape-room":
        return False
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)
        for name in exp.reports:
            (path/name).write_bytes(files[name])
        validate_matched_results(path)
    return True
