from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path


DATASET = "emmarex/plantdisease"


def authentication_help(error: Exception) -> str:
    token_hint = "KAGGLE_API_TOKEN is set for this process." if os.getenv("KAGGLE_API_TOKEN") else "KAGGLE_API_TOKEN is not set."
    access_token_path = Path.home() / ".kaggle" / "access_token"
    access_token_hint = (
        f"Access token file found at {access_token_path}."
        if access_token_path.exists()
        else f"Access token file not found at {access_token_path}."
    )
    return (
        "Kaggle authentication is not configured for the installed Kaggle client.\n\n"
        f"- {token_hint}\n"
        f"- {access_token_hint}\n\n"
        "Recommended options:\n"
        "1. Upgrade the Kaggle client: python -m pip install --upgrade kaggle\n"
        "2. For the newer access-token flow, set KAGGLE_API_TOKEN in this shell.\n"
        "3. For the legacy flow, place kaggle.json at C:\\Users\\Vijay\\.kaggle\\kaggle.json.\n\n"
        f"Original Kaggle error: {error}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Kaggle PlantDisease dataset.")
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / "plantdisease.zip"

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise SystemExit("Install the Kaggle client with: python -m pip install kaggle") from exc
    except OSError as exc:
        raise SystemExit(authentication_help(exc)) from exc

    api = KaggleApi()
    try:
        api.authenticate()
    except OSError as exc:
        raise SystemExit(authentication_help(exc)) from exc
    api.dataset_download_files(DATASET, path=str(args.output), quiet=False)

    downloaded = next(args.output.glob("*.zip"), archive if archive.exists() else None)
    if downloaded is None:
        raise SystemExit("Download finished, but no zip archive was found.")

    with zipfile.ZipFile(downloaded, "r") as zf:
        zf.extractall(args.output)

    if not args.keep_zip:
        downloaded.unlink(missing_ok=True)

    print(f"Dataset extracted to {args.output.resolve()}")


if __name__ == "__main__":
    main()
