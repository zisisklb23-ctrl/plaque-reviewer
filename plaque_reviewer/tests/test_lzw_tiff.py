"""LZW-compressed TIFFs must be readable.

Microscope software commonly writes 16-bit TIFFs with LZW compression. tifffile
reads those only when the ``imagecodecs`` package is installed, and nothing in
the code imports it by name, so a missing dependency would only show up as a
failed read on real data. This test fails in that case.
"""

import numpy as np
import tifffile
from skimage import io


def test_lzw_compressed_16bit_tiff_reads_back_exactly(tmp_path):
    frame = (np.arange(128 * 128, dtype=np.uint32) % 65536).astype(np.uint16).reshape(128, 128)
    path = tmp_path / "field_520.tif"
    tifffile.imwrite(path, frame, compression="lzw")

    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].compression.name == "LZW"
    assert np.array_equal(tifffile.imread(path), frame)
    assert np.array_equal(io.imread(path), frame)
