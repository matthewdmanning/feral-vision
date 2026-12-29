"""Read the EXIF orientation of an image file.

Cameras store a photo as the sensor saw it, and add a tag that says how to turn
it upright. Viewers and labeling tools show the upright image, so boxes and masks
describe that image.
"""

from __future__ import annotations

from PIL import ExifTags, Image

UPRIGHT = 1
# These orientations turn the image by 90 degrees, so height and width change places.
SIDEWAYS_ORIENTATIONS = frozenset({5, 6, 7, 8})


def exif_orientation(image: Image.Image) -> int:
    """Return the EXIF orientation of an open image, from 1 to 8.

    Pixels are not decoded, unlike in ``Image.getexif``, which loads a PNG file to
    look for a tag after its pixels. TorchVision does not read such a tag either.

    Parameters
    ----------
    image : PIL.Image.Image
        Opened image file.

    Returns
    -------
    int
        Orientation, or :data:`UPRIGHT` when the file has no valid tag.
    """
    exif = Image.Exif()
    try:
        exif.load(image.info.get("exif", b""))
    except SyntaxError:  # damaged EXIF data, which TorchVision ignores too
        return UPRIGHT
    orientation = exif.get(ExifTags.Base.Orientation, UPRIGHT)
    return orientation if orientation in range(1, 9) else UPRIGHT
