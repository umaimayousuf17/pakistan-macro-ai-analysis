from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd


class DataLoaderError(Exception):
    """Custom exception for data loading and file validation errors."""


class DataLoader:
    """Loads and validates raw macroeconomic indicator files (.csv, .xlsx, .xls)."""

    SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

    def __init__(self, raw_dir: str = "data/raw", processed_dir: str = "data/processed") -> None:
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.datasets: Dict[str, pd.DataFrame] = {}

    def validate_file_path(self, file_path: str | Path) -> Path:
        """Check that the file exists, is a file, and has a supported extension."""
        path = Path(file_path)
        if not path.is_absolute() and not path.exists():
            candidate = self.raw_dir / path
            if candidate.exists():
                path = candidate

        if not path.exists() or not path.is_file():
            raise DataLoaderError(f"File not found: {path}")

        suffix = path.suffix.lower()
        if suffix not in self.SUPPORTED_EXTENSIONS:
            raise DataLoaderError(
                f"Unsupported file format '{suffix}' for '{path.name}'. "
                f"Supported formats: {sorted(self.SUPPORTED_EXTENSIONS)}"
            )
        return path

    def load_file(
        self,
        file_path: str | Path,
        indicator_name: Optional[str] = None,
        sheet_name: int | str = 0,
    ) -> pd.DataFrame:
        """Load a CSV or Excel file safely and store it in self.datasets."""
        valid_path = self.validate_file_path(file_path)
        suffix = valid_path.suffix.lower()

        try:
            if suffix == ".csv":
                df = pd.read_csv(valid_path)
            else:
                df = pd.read_excel(valid_path, sheet_name=sheet_name)

            if df.empty:
                raise DataLoaderError(f"Loaded dataset is empty: {valid_path.name}")

            key = indicator_name or valid_path.stem
            self.datasets[key] = df
            return df
        except DataLoaderError:
            raise
        except Exception as exc:
            raise DataLoaderError(f"Failed to read '{valid_path.name}': {exc}") from exc

    def list_raw_files(self) -> List[Path]:
        """List all supported raw data files inside raw_dir."""
        if not self.raw_dir.exists():
            raise DataLoaderError(f"Raw data directory does not exist: {self.raw_dir}")

        return sorted(
            p for p in self.raw_dir.iterdir()
            if p.is_file() and p.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )

    def get_summary(self, indicator_name: str) -> Dict[str, object]:
        """Return basic shape, column names, and missing value counts for a loaded dataset."""
        if indicator_name not in self.datasets:
            raise DataLoaderError(f"Indicator '{indicator_name}' has not been loaded yet.")

        df = self.datasets[indicator_name]
        return {
            "indicator": indicator_name,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        }