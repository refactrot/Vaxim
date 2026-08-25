from PIL import Image
import pytest

from vaxim.deployment.visualizations import tint_picture


def test_tint_picture_colors_a_png_and_preserves_alpha(tmp_path):
    source = Image.new("RGBA", (2, 1))
    source.putdata([(255, 255, 255, 255), (128, 128, 128, 64)])
    path = tmp_path / "picture.png"
    source.save(path)

    tinted = tint_picture(path, "#175cd3")

    assert tinted.mode == "RGBA"
    assert tinted.getpixel((0, 0)) == (23, 92, 211, 255)
    assert tinted.getpixel((1, 0))[3] == 64
    assert tinted.getpixel((1, 0))[:3] == (11, 46, 105)


@pytest.mark.parametrize("color", ["#175cd", "blue", "#175cd3ff"])
def test_tint_picture_rejects_invalid_hex_codes(color):
    with pytest.raises(ValueError, match="six-digit"):
        tint_picture(Image.new("RGBA", (1, 1)), color)
