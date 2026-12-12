"""Verify the frozen volatility bundle independently of online forecasting."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from imoex.ml.features import HORIZON
from imoex.volatility.train import (
    DEFAULT_ARTIFACTS,
    RELEASE_FORMAT,
    REPORT_NAMES,
    release_id,
)


@dataclass(frozen=True)
class Release:
    directory: Path
    metadata: dict
    model: object

    @property
    def version(self) -> str:
        return self.metadata["model_version"]


def active_version(
    artifacts: Path = DEFAULT_ARTIFACTS, *, pointer="active_model.json"
) -> str:
    version = json.loads((artifacts / pointer).read_text(encoding="utf-8"))[
        "model_version"
    ]
    if not isinstance(version, str) or re.fullmatch(r"[0-9a-f]{16}", version) is None:
        raise ValueError("Некорректный идентификатор модели")
    return version


def verify_release_reports(directory: Path, metadata: dict) -> None:
    if "format_version" not in metadata:
        return
    report_hashes = metadata.get("report_sha256")
    if (
        metadata["format_version"] != RELEASE_FORMAT
        or not isinstance(report_hashes, dict)
        or set(report_hashes) != set(REPORT_NAMES)
        or any(
            report_hashes[name]
            != hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in REPORT_NAMES
        )
    ):
        raise ValueError("Отчёты модели несовместимы или повреждены")


def load_release(
    artifacts: Path = DEFAULT_ARTIFACTS, version: str | None = None
) -> Release:
    version = active_version(artifacts) if version is None else version
    if re.fullmatch(r"[0-9a-f]{16}", version) is None:
        raise ValueError("Некорректный идентификатор модели")
    directory = artifacts / version
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    model_path = directory / "model.joblib"
    if (
        metadata["model_version"] != version
        or release_id(metadata) != version
        or metadata["horizon"] != HORIZON
        or metadata["unit"] != "percent_per_session"
        or metadata["versions"]["sklearn"] != sklearn.__version__
        or metadata["versions"]["numpy"] != np.__version__
        or metadata["versions"]["pandas"] != pd.__version__
        or metadata["versions"]["joblib"] != joblib.__version__
        or metadata["model_sha256"]
        != hashlib.sha256(model_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Артефакт модели несовместим или повреждён")
    verify_release_reports(directory, metadata)
    model = joblib.load(model_path)
    if list(model.feature_names_in_) != metadata["features"]:
        raise ValueError("Схема признаков модели отличается от метаданных")
    return Release(directory, metadata, model)
