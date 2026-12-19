"""Central paths and settings, so every module agrees on where things live."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "olist.db"
PROCESSED_DIR = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"

# Olist orders are sparse before Feb 2017 (Jan 2017 has zero-order days while the
# platform ramped up) and stop in late Aug 2018 (data export cut-off), so analysis is
# limited to the window where daily volumes are complete.
ANALYSIS_START = "2017-02-01"
ANALYSIS_END = "2018-08-22"
