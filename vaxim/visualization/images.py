"""Images for Vaxim generated artifacts."""
from __future__ import annotations
import re
from pathlib import Path
from PIL import Image, ImageOps

_HEX_COLOR = re.compile(r"^#?[0-9a-fA-F]{6}$")


def tint_picture(picture: str | Path | Image.Image, hex_code: str) -> Image.Image:
    """Return a PNG image tinted with ``hex_code`` while preserving its alpha.

    ``picture`` may be a PNG path or an already-open Pillow image.  The input
    image is not modified; the caller receives a new RGBA image.
    """

    if not isinstance(hex_code, str) or not _HEX_COLOR.fullmatch(hex_code):
        raise ValueError("hex_code must be a six-digit hexadecimal color, e.g. '#175cd3'")
    color = f"#{hex_code.lstrip('#')}"

    if isinstance(picture, Image.Image):
        image = picture.copy()
    else:
        path = Path(picture)
        if path.suffix.lower() != ".png":
            raise ValueError("picture must be a PNG file")
        with Image.open(path) as source:
            if source.format != "PNG":
                raise ValueError("picture must be a PNG file")
            image = source.copy()

    rgba = image.convert("RGBA")
    tinted = ImageOps.colorize(rgba.convert("L"), black="#000000", white=color)
    tinted.putalpha(rgba.getchannel("A"))
    return tinted
