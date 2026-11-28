"""Download the public Indian crop-yield CSV into data/crop_yield.csv."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
URLS = [
    "https://raw.githubusercontent.com/atharv-sh/crop_yeild_dataset/main/crop_yield.csv",
    "https://raw.githubusercontent.com/Aswins10/Agricultural-Crop-Yield-in-Indian-States-Dataset/main/crop_yield.csv",
]

for url in URLS:
    try:
        df = pd.read_csv(url)
        if "Yield" not in df.columns:
            raise ValueError("Dataset did not contain a Yield target column")
        out = DATA_DIR / "crop_yield.csv"
        df.to_csv(out, index=False)
        print(f"Downloaded {len(df):,} rows -> {out}")
        break
    except Exception as exc:
        print(f"Download failed from {url}: {exc}")
else:
    raise SystemExit("Could not download dataset. Check internet access and try again.")
