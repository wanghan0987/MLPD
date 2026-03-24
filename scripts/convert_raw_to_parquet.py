from __future__ import annotations

from pathlib import Path
import pandas as pd

RAW_ROOT = Path(r"C:\Users\Han Wang\projects\data\MLPD\raw")
DATAMART = RAW_ROOT / "MLPD_datamart"
PROCESSED_ROOT = Path(r"C:\Users\Han Wang\projects\data\MLPD\processed")
PANEL_OUT = PROCESSED_ROOT / "panel"
SNAPSHOT_OUT = PROCESSED_ROOT / "snapshots"

TXT_FILE = DATAMART / "mlpdy25q2_txt.txt"
SNAPSHOT_FILES = [
    DATAMART / "mlpd_y1994q1_y2008q4.csv.xlsx",
    DATAMART / "mlpd_y2009q1_y2025q2.csv.xlsx",
]

CHUNKSIZE = 200_000


def ensure_dirs() -> None:
    PANEL_OUT.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_OUT.mkdir(parents=True, exist_ok=True)


def convert_panel_txt() -> None:
    if not TXT_FILE.exists():
        raise FileNotFoundError(f"Missing panel file: {TXT_FILE}")

    print(f"Converting panel TXT: {TXT_FILE}")
    chunk_iter = pd.read_csv(
        TXT_FILE,
        sep="|",
        low_memory=False,
        chunksize=CHUNKSIZE,
    )

    manifest_rows = []
    for i, chunk in enumerate(chunk_iter, start=1):
        out_path = PANEL_OUT / f"mlpdy25q2_part_{i:03d}.parquet"
        chunk.to_parquet(out_path, index=False)
        manifest_rows.append(
            {
                "part": i,
                "file": out_path.name,
                "rows": len(chunk),
                "columns": len(chunk.columns),
            }
        )
        print(f"  wrote {out_path.name}: {len(chunk):,} rows")

    pd.DataFrame(manifest_rows).to_csv(PANEL_OUT / "manifest.csv", index=False)
    print(f"Panel conversion complete: {len(manifest_rows)} part files")


def convert_snapshots() -> None:
    for src in SNAPSHOT_FILES:
        if not src.exists():
            raise FileNotFoundError(f"Missing snapshot file: {src}")
        print(f"Converting snapshot XLSX: {src.name}")
        df = pd.read_excel(src)
        out_path = SNAPSHOT_OUT / f"{src.stem}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"  wrote {out_path.name}: {len(df):,} rows")


def write_readme_note() -> None:
    note = PROCESSED_ROOT / "README.txt"
    note.write_text(
        "Generated files:\n"
        "- processed/panel/mlpdy25q2_part_###.parquet\n"
        "- processed/panel/manifest.csv\n"
        "- processed/snapshots/*.parquet\n\n"
        "Reason: the full panel TXT is large, so it is split into chunked parquet parts for easier loading.\n",
        encoding="utf-8",
    )


def main() -> None:
    ensure_dirs()
    convert_panel_txt()
    convert_snapshots()
    write_readme_note()
    print("All conversions finished.")


if __name__ == "__main__":
    main()
