"""
Backend - review service.
Reads and validates review CSV files.
"""
import pandas as pd

REQUIRED_COLUMNS = ("urun", "yorum")


class InvalidReviewFileError(ValueError):
    """Raised when a CSV file does not have the expected columns."""


def load_reviews(source) -> pd.DataFrame:
    """Read a CSV (file path or uploaded file) and return a clean DataFrame with urun / yorum columns."""
    df = pd.read_csv(source)

    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise InvalidReviewFileError(f"Missing column(s): {', '.join(missing)}. Expected: urun, yorum")

    df = df[list(REQUIRED_COLUMNS)].dropna()
    df["urun"] = df["urun"].astype(str).str.strip()
    df["yorum"] = df["yorum"].astype(str).str.strip()
    df = df[(df["urun"] != "") & (df["yorum"] != "")].drop_duplicates()
    return df.reset_index(drop=True)


def list_products(df: pd.DataFrame) -> list[str]:
    """Product names in the order they first appear in the file."""
    return df["urun"].drop_duplicates().tolist()
