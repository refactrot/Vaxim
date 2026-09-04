import zipfile

from vaxim.mobility.cbsa import NATIONAL_NHTS_CBSA, resolve_cbsa


def test_resolve_cbsa_from_cached_census_delineation_file(tmp_path):
    path = tmp_path / "web" / "cbsa" / "list1_2023.xlsx"
    path.parent.mkdir(parents=True)
    sheet = '''<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>CBSA Code</t></is></c><c r="B1" t="inlineStr"><is><t>County/County Equivalent</t></is></c><c r="C1" t="inlineStr"><is><t>FIPS State Code</t></is></c></row><row r="2"><c r="A2" t="inlineStr"><is><t>16980</t></is></c><c r="B2" t="inlineStr"><is><t>Cook County</t></is></c><c r="C2" t="inlineStr"><is><t>17</t></is></c></row></sheetData></worksheet>'''
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", sheet)

    assert resolve_cbsa("Cook County", "IL", cache_dir=tmp_path) == "16980"
    assert resolve_cbsa("Outside County", "IL", cache_dir=tmp_path) == NATIONAL_NHTS_CBSA
