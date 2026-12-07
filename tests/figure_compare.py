"""Committed-figure comparison policy (Phase 8B-R1).

The committed figures were generated on the original scientific reference environment,
macOS arm64.  Two different guarantees are checked:

* **Reference environment (macOS arm64):** the regenerated PNG must equal the committed
  file *byte for byte* (the original Phase 5D / 7B-R4 guarantee, unchanged).
* **Any other platform (hosted Linux CI):** the regenerated PNG must decode to the
  *same image*: a valid PNG, identical dimensions and mode, and identical decoded RGBA
  pixels.

Why the second criterion has zero tolerance, and why that is sufficient.  A PNG file is
the pixel raster passed through a DEFLATE compressor.  Hosted Linux CI regenerates every
committed figure (matplotlib 3.11.2, FreeType 2.14.3, the hash-locked wheels) to a
raster that is *pixel-identical* to the committed one, while the compressed byte stream
differs, because the zlib implementations on the two platforms emit different (equally
valid) streams.  Evidence: for all 11 Phase 5D figures and all 7 final-holdout figures
the maximum decoded channel difference was 0 on hosted ubuntu-24.04 (diagnostic run
47929381591; see docs/reproducibility.md).  There is therefore nothing for a numerical
tolerance to absorb.  The tolerances are

* ``MAX_CHANNEL_DIFFERENCE = 0`` (no decoded RGBA channel may differ), and
* ``MAX_DIFFERING_PIXEL_FRACTION = 0.0`` (no decoded pixel may differ).

They are fixed constants, not parameters of the tests that apply them.  A non-zero
value would be a reporting decision (it could hide a changed plotted value, axis,
label or legend) and must never be set to make a platform pass.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from ci_support import is_reference_environment

MAX_CHANNEL_DIFFERENCE = 0
MAX_DIFFERING_PIXEL_FRACTION = 0.0


class FigureMismatchError(AssertionError):
    """The regenerated figure does not agree with the committed reference figure."""


def _decode(data: bytes, label: str) -> tuple[Image.Image, np.ndarray]:
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise FigureMismatchError(f"{label}: not a PNG file")
    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()  # checks the chunk structure and CRCs
        image = Image.open(io.BytesIO(data))
        image.load()  # decodes every pixel (raises on a corrupt stream)
    except Exception as exc:
        raise FigureMismatchError(
            f"{label}: does not decode as a valid PNG ({exc})"
        ) from exc
    return image, np.asarray(image.convert("RGBA"), dtype=np.int16)


def compare_png_bytes(committed: bytes, regenerated: bytes) -> dict[str, float | int]:
    """Cross-platform comparison: valid decoding, same size and mode, same pixels.

    Returns the measured statistics; raises :class:`FigureMismatchError` when a
    tolerance above is exceeded.
    """
    ci, ca = _decode(committed, "committed figure")
    ri, ra = _decode(regenerated, "regenerated figure")
    if ci.size != ri.size:
        raise FigureMismatchError(f"image dimensions differ: {ci.size} vs {ri.size}")
    if ci.mode != ri.mode:
        raise FigureMismatchError(f"image modes differ: {ci.mode} vs {ri.mode}")
    diff = np.abs(ca - ra).max(axis=2)
    max_diff = int(diff.max()) if diff.size else 0
    fraction = float((diff > 0).sum()) / max(diff.size, 1)
    if max_diff > MAX_CHANNEL_DIFFERENCE or fraction > MAX_DIFFERING_PIXEL_FRACTION:
        raise FigureMismatchError(
            f"decoded pixels differ: max channel difference {max_diff} "
            f"(allowed {MAX_CHANNEL_DIFFERENCE}), differing pixels {fraction:.6f} "
            f"(allowed {MAX_DIFFERING_PIXEL_FRACTION})"
        )
    return {"max_channel_difference": max_diff, "differing_pixel_fraction": fraction}


def assert_matches_committed_figure(committed: Path, regenerated: Path) -> None:
    """Byte-exact on the reference environment, decoded-pixel-exact elsewhere."""
    reference = committed.read_bytes()
    produced = regenerated.read_bytes()
    if is_reference_environment():
        assert reference == produced, f"{committed.name}: bytes differ on the reference"
        return
    try:
        compare_png_bytes(reference, produced)
    except FigureMismatchError as exc:
        raise AssertionError(f"{committed.name}: {exc}") from exc
