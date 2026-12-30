"""Daily US industry portfolio returns (in percent) from the Kenneth French library."""

import io
import re
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
DATA = Path(__file__).parent / "data"


def load_returns(n_assets):
    name = f"{n_assets}_Industry_Portfolios_daily_CSV.zip"
    path = DATA / name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        # other jobs may be reading the same file
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            download = Path(tmp) / name
            urllib.request.urlretrieve(URL + name, download)
            download.replace(path)
    with zipfile.ZipFile(path) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")

    # the first table has the daily value-weighted returns
    lines = text.replace("\r", "").split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith(","))
    end = start + 1
    while re.match(r"\s*\d{8}\s*,", lines[end]):
        end += 1
    df = pd.read_csv(io.StringIO("\n".join(lines[start:end])), index_col=0)
    df.index = pd.to_datetime(df.index.astype(str).str.strip(), format="%Y%m%d")
    df.columns = df.columns.str.strip()

    # two of the 49 industries start late, so that set begins in 1969
    df = df.astype(float).loc["1969-07-01" if n_assets == 49 else "1963-07-01":]
    return df[(df > -99).all(axis=1)].loc[:"2026-08-31"]  # -99.99 and -999 mean missing
