"""
Backend - review service.
Reads and validates review CSV files and runs the analysis for two products.
"""
import pandas as pd

from core.analyzer import analyze_product, compare_report

REQUIRED_COLUMNS = ("urun", "yorum")
COLUMN_ALIASES = {"ürün": "urun", "product": "urun", "review": "yorum", "comment": "yorum"}


class InvalidReviewFileError(ValueError):
    """Raised when a CSV file cannot be read or does not have the expected columns."""


def load_reviews(source) -> pd.DataFrame:
    """Read a CSV (file path or uploaded file) and return a clean DataFrame with urun / yorum columns."""
    try:
        df = pd.read_csv(source)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise InvalidReviewFileError(f"Could not read the CSV file: {e}") from e

    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns=COLUMN_ALIASES)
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


def compare_products(df: pd.DataFrame, product_a: str, product_b: str, classify) -> dict:
    """Analyze two products and build the comparison report."""
    res_a = analyze_product(df.loc[df["urun"] == product_a, "yorum"].tolist(), classify)
    res_b = analyze_product(df.loc[df["urun"] == product_b, "yorum"].tolist(), classify)
    return {"a": res_a, "b": res_b, "report": compare_report(product_a, res_a, product_b, res_b)}
