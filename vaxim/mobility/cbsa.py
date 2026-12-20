"""Resolve a county and state to its official Core-Based Statistical Area."""
from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen
from xml.etree import ElementTree
from vaxim.network import resilient_call


CBSA_DELINEATION_URL = "https://www2.census.gov/programs-surveys/metro-micro/geographies/reference-files/2023/delineation-files/list1_2023.xlsx"
# NHTS uses XXXXX for its nationally representative sample that is not tied to
# a disclosed metropolitan-area add-on. It is the appropriate fallback when a
# county cannot be assigned uniquely to a CBSA.
NATIONAL_NHTS_CBSA = "XXXXX"
STATE_FIPS = {
    "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06", "CO": "08", "CT": "09", "DE": "10", "DC": "11", "FL": "12", "GA": "13", "HI": "15", "ID": "16", "IL": "17", "IN": "18", "IA": "19", "KS": "20", "KY": "21", "LA": "22", "ME": "23", "MD": "24", "MA": "25", "MI": "26", "MN": "27", "MS": "28", "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33", "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38", "OH": "39", "OK": "40", "OR": "41", "PA": "42", "RI": "44", "SC": "45", "SD": "46", "TN": "47", "TX": "48", "UT": "49", "VT": "50", "VA": "51", "WA": "53", "WV": "54", "WI": "55", "WY": "56",
}
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _normalise_county(value: str) -> str:
    value = re.sub(r"\b(county|parish|borough|municipality|census area|city and borough|city)\b", "", value.casefold())
    return re.sub(r"[^a-z0-9]+", "", value)


def _cell_text(cell: ElementTree.Element, shared: list[str]) -> str:
    cell_type = cell.get("t")
    if cell_type == "inlineStr":
        return "".join(cell.itertext()).strip()
    value = cell.find(f"{_NS}v")
    if value is None or value.text is None:
        return ""
    return shared[int(value.text)] if cell_type == "s" else value.text


def _column_index(reference: str) -> int:
    result = 0
    for letter in re.match(r"[A-Z]+", reference).group(0):
        result = result * 26 + ord(letter) - ord("A") + 1
    return result - 1


def _xlsx_rows(path: Path) -> list[list[str]]:
    with zipfile.ZipFile(path) as source:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in source.namelist():
            root = ElementTree.fromstring(source.read("xl/sharedStrings.xml"))
            shared = ["".join(item.itertext()) for item in root.findall(f"{_NS}si")]
        root = ElementTree.fromstring(source.read("xl/worksheets/sheet1.xml"))
        rows: list[list[str]] = []
        for row in root.findall(f".//{_NS}row"):
            values: dict[int, str] = {}
            for cell in row.findall(f"{_NS}c"):
                reference = cell.get("r", "A1")
                values[_column_index(reference)] = _cell_text(cell, shared)
            rows.append([values.get(index, "") for index in range(max(values, default=-1) + 1)])
    return rows


def _download_delineation(destination: Path) -> Path:
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    def invoke() -> Path:
        request = Request(CBSA_DELINEATION_URL, headers={"User-Agent": "Vaxim-CBSA-Resolver/1.0"})
        with urlopen(request, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if partial.stat().st_size == 0:
            raise ValueError("Census CBSA delineation download was empty")
        partial.replace(destination)
        return destination
    try:
        return resilient_call(
            service="census", operation="cbsa-delineation", fingerprint={"url": CBSA_DELINEATION_URL},
            providers=(("census", invoke),), cache=False,
        ).value
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def resolve_cbsa(county: str, state: str, *, cache_dir: str | Path = "data") -> str:
    """Return a July-2023 CBSA code, or NHTS's national fallback ``XXXXX``.

    The Census delineation file is cached under ``cache_dir``. A county outside
    a CBSA, or one with multiple matching entries, returns the nationally
    generalizable NHTS pool rather than arbitrarily selecting a metro area.
    """
    if not county.strip():
        raise ValueError("county must not be empty")
    state_code = state.strip().upper()
    if state_code not in STATE_FIPS:
        raise ValueError("state must be a two-letter postal abbreviation")
    path = _download_delineation(Path(cache_dir) / "web" / "cbsa" / "list1_2023.xlsx")
    rows = _xlsx_rows(path)
    if not rows:
        raise ValueError("Census CBSA delineation file was empty")
    required = ("cbsa code", "county/county equivalent", "fips state code")
    header_row = next(
        (
            index for index, row in enumerate(rows)
            if set(required).issubset({value.strip().casefold() for value in row})
        ),
        None,
    )
    if header_row is None:
        raise ValueError("Census CBSA delineation file has an unexpected layout")
    header = {value.strip().casefold(): index for index, value in enumerate(rows[header_row])}
    expected_county = _normalise_county(county)
    matches = {
        row[header["cbsa code"]].zfill(5)
        for row in rows[header_row + 1:]
        if len(row) > max(header[key] for key in required)
        and row[header["fips state code"]].zfill(2) == STATE_FIPS[state_code]
        and _normalise_county(row[header["county/county equivalent"]]) == expected_county
        and row[header["cbsa code"]].strip()
    }
    return matches.pop() if len(matches) == 1 else NATIONAL_NHTS_CBSA
