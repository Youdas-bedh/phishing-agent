"""Create reproducible train, validation, and test datasets from raw emails."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
TEXT_COLUMNS = ("subject", "body", "text_combined", "sender", "receiver", "urls")


def build_text(frame: pd.DataFrame) -> pd.Series:
    """Combine available email fields into one model-ready text column."""
    available_columns = [column for column in TEXT_COLUMNS if column in frame.columns]
    if not available_columns:
        raise ValueError("No supported text column was found.")

    return (
        frame[available_columns]
        .fillna("")
        .astype(str)
        .apply(lambda row: " ".join(value.strip() for value in row if value.strip()), axis=1)
    )


def load_raw_datasets(raw_dir: Path) -> pd.DataFrame:
    """Read all CSV files in ``raw_dir`` and standardize them."""
    datasets: list[pd.DataFrame] = []

    for csv_path in sorted(raw_dir.glob("*.csv")):
        frame = pd.read_csv(csv_path, low_memory=False)
        if "label" not in frame.columns:
            raise ValueError(f"{csv_path.name} has no 'label' column.")

        standardized = pd.DataFrame(
            {
                "text": build_text(frame),
                "label": pd.to_numeric(frame["label"], errors="coerce"),
                "source": csv_path.stem,
            }
        )
        datasets.append(standardized)

    if not datasets:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    dataset = pd.concat(datasets, ignore_index=True)
    dataset = dataset.dropna(subset=["label"])
    dataset = dataset[dataset["label"].isin([0, 1])]
    dataset["label"] = dataset["label"].astype(int)
    dataset["text"] = dataset["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    dataset = dataset[dataset["text"].str.len() > 0]

    # Exact duplicate messages must not be present across train and evaluation sets.
    return dataset.drop_duplicates(subset=["text"]).reset_index(drop=True)


def split_dataset(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified 70/15/15 train/validation/test partitions."""
    train, remaining = train_test_split(
        dataset,
        test_size=0.30,
        stratify=dataset["label"],
        random_state=RANDOM_STATE,
    )
    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        stratify=remaining["label"],
        random_state=RANDOM_STATE,
    )
    return train, validation, test


def save_splits(raw_dir: Path, output_dir: Path) -> None:
    """Prepare and persist splits, printing their label distributions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_raw_datasets(raw_dir)
    splits = dict(zip(("train", "validation", "test"), split_dataset(dataset)))

    for name, split in splits.items():
        split = split.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
        split.to_csv(output_dir / f"{name}.csv", index=False)
        counts = split["label"].value_counts().sort_index().to_dict()
        print(f"{name:10} rows={len(split):6} labels={counts}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    save_splits(arguments.raw_dir, arguments.output_dir)
