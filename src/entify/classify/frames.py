import io

from fastapi import HTTPException, Request
from PIL import Image

from entify.images import open_upright
from entify.web import read_body

MAX_FRAME_BYTES = 10 * 1024 * 1024
MAX_FRAME_SIDE = 1920


def read_frame(data):
    """A camera frame sent by a page, at most MAX_FRAME_SIDE pixels wide and high; raises OSError if it is no image."""
    image = open_upright(io.BytesIO(data))
    image.thumbnail((MAX_FRAME_SIDE, MAX_FRAME_SIDE), Image.Resampling.BILINEAR)
    return image


async def frame_from(request: Request):
    """The camera frame in the request body; raises a 400 HTTPException if it is missing, too large or no image."""
    data = await read_body(request, MAX_FRAME_BYTES)
    try:
        return read_frame(data)
    except OSError:
        raise HTTPException(400, "not an image") from None
