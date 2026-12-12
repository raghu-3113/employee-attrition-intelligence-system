"""Verify the original IBM sample from Kaggle without modifying the repository."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd

from attrition.data import DATA, TARGET, fingerprint

SOURCE_SHA256 = "a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659"
REMOVED = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]


def verify(source: Path, bundled: Path = DATA) -> str:
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError(
            "Source differs from the original v1 CSV. Check the download and line endings."
        )
    frame = pd.read_csv(BytesIO(raw)).drop(columns=REMOVED)
    frame[TARGET] = frame[TARGET].map({"Yes": 1, "No": 0})
    normalized = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    digest = hashlib.sha256(normalized).hexdigest()
    if digest != fingerprint(bundled):
        raise ValueError("The bundled data differs from the normalized source.")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original CSV extracted from the Kaggle v1 ZIP.")
    args = parser.parse_args()
    try:
        print("Verified normalized SHA-256", verify(args.source))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
