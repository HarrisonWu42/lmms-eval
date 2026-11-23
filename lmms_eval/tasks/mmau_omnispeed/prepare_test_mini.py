"""Prepare MMAU Mini Parquet for the built-in Datasets loader (including 4.x)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def prepare_test_mini(source: Path, output: Path) -> int:
    """Normalize category types while preserving records, order and raw JSON."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("Output must differ from the source JSON")
    records = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("MMAU test-mini manifest must be a JSON array")
    normalized = []
    seen = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"MMAU test-mini row {index} is not an object")
        row = dict(record)
        sample_id = str(row.get("id", "")).strip()
        if not sample_id:
            raise ValueError(f"MMAU test-mini row {index} has no id")
        if sample_id in seen:
            raise ValueError(f"Duplicate MMAU test-mini id: {sample_id}")
        seen.add(sample_id)
        category = row.get("category")
        if isinstance(category, list) and len(category) == 1:
            category = category[0]
        if not isinstance(category, str):
            raise ValueError(f"MMAU test-mini sample {sample_id!r} has invalid category: {category!r}")
        row["category"] = category
        normalized.append(row)
    table = pa.Table.from_pylist(normalized)
    pq.write_table(table, output)
    return len(normalized)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original mmau-test-mini.json")
    parser.add_argument("--output", type=Path, help="Defaults to mmau-test-mini.parquet beside the input")
    args = parser.parse_args()
    output = args.output or args.source.with_suffix(".parquet")
    count = prepare_test_mini(args.source, output)
    print(f"Prepared {count} records: {output}")


if __name__ == "__main__":
    main()
