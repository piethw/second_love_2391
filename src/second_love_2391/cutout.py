"""
Cut a garment out of a photo, so that the models look only at the garment.

OpenCV GrabCut finds the garment on its own: first a quick guess on a small copy of the photo,
then a second, more careful step on the full size. The result is either a preview with a
see-through background (to show on a checkerboard) or the final image: the garment on a black
background, cut to the garment and square. Black is used because the models were trained with it.
"""

import cv2
import numpy as np
from PIL import Image

MAX_SIDE = 640            # the photo is shrunk to this size first, GrabCut is slow on big images
OUTPUT_SIDE = 512         # longest side of the final, cropped image
AUTO_SIDE = 320           # the first guess is made on a smaller copy (much faster)
AUTO_MARGIN = 0.04        # the first guess leaves this margin (share of width and height) around the photo
BORDER_SHARE = 0.03       # the outer edge of a photo is probably background
CORE_DEPTH = 0.12         # sure garment: pixels deeper than this share of the deepest point of the first guess
MIN_GARMENT_SHARE = 0.02  # the garment that GrabCut finds must be at least 2 % of the photo
PADDING = 0.04            # black border around the garment, as a share of its size


class CutoutError(ValueError):
    """No garment was found in the photo."""


def _first_guess(bgr):
    """
    A first guess of the garment: GrabCut with a frame that leaves a small margin around the
    photo (the garment is usually in the middle). It runs on a small copy of the photo, because
    that is much faster and good enough for a first guess.

    Returns a mask of the same size as the photo: 1 = garment, 0 = background.
    """
    height, width = bgr.shape[:2]
    scale = min(1.0, AUTO_SIDE / max(height, width))
    small = cv2.resize(bgr, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    small_height, small_width = small.shape[:2]
    margin_x, margin_y = int(AUTO_MARGIN * small_width), int(AUTO_MARGIN * small_height)
    frame = (margin_x, margin_y, small_width - 2 * margin_x, small_height - 2 * margin_y)
    mask = np.zeros((small_height, small_width), np.uint8)
    try:
        cv2.grabCut(small, mask, frame, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:                                      # for example: a photo that is far too small
        return np.zeros((height, width), np.uint8)
    guess = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    guess = cv2.resize(guess, (width, height), interpolation=cv2.INTER_LINEAR)
    return (guess > 127).astype(np.uint8)


def _garment_core(guess):
    """
    The thick middle of the biggest piece of the first guess: the pixels that are deeper inside
    than CORE_DEPTH times the deepest pixel.

    Returns a boolean array (True = sure garment), or None if the guess is empty.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(guess, connectivity=8)
    if count <= 1:
        return None
    piece = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    distance = cv2.distanceTransform(piece, cv2.DIST_L2, 5)
    if distance.max() < 3:
        return None
    return (distance >= CORE_DEPTH * distance.max()) & (piece == 1)


def _start_mask(guess):
    """
    The starting mask for the second GrabCut step: probably garment inside the first guess,
    probably background outside and along the outer edge of the photo, sure garment in the
    thick middle of the guess.

    Returns the mask and the sure-garment area (or None).
    """
    height, width = guess.shape
    mask = np.where(guess == 1, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    border = max(2, int(BORDER_SHARE * max(height, width)))
    mask[:border, :] = cv2.GC_PR_BGD
    mask[-border:, :] = cv2.GC_PR_BGD
    mask[:, :border] = cv2.GC_PR_BGD
    mask[:, -border:] = cv2.GC_PR_BGD
    core = _garment_core(guess)
    if core is not None:
        mask[core] = cv2.GC_FGD
    return mask, core


def _find_garment(bgr, mask, core):
    """
    Let GrabCut find the exact edge of the garment, starting from `mask`.

    Returns a mask: 255 = garment, 0 = background.
    """
    background_model = np.zeros((1, 65), np.float64)
    garment_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, mask, None, background_model, garment_model, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error as error:                             # for example: nothing is left that could be garment
        raise CutoutError("No garment was found.") from error
    garment = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Keep only the piece that holds the sure-garment area (otherwise the biggest piece), and close small holes
    count, labels, stats, _ = cv2.connectedComponentsWithStats(garment, connectivity=8)
    if count <= 1:
        raise CutoutError("No garment was found.")
    piece = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if core is not None and (labels[core] > 0).any():
        piece = int(np.bincount(labels[core][labels[core] > 0]).argmax())
    garment = np.where(labels == piece, 255, 0).astype(np.uint8)
    size = max(garment.shape)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, size // 100) | 1,) * 2)
    garment = cv2.morphologyEx(garment, cv2.MORPH_CLOSE, kernel)

    if garment.sum() / 255 < MIN_GARMENT_SHARE * garment.size:
        raise CutoutError("No garment was found.")
    return garment


def _black_square(rgb, garment):
    """Black background, cut to the garment, made square with a black border (nothing is squeezed)."""
    rgb = rgb * (garment[:, :, None] // 255)               # everything that is not garment becomes black
    x, y, box_w, box_h = cv2.boundingRect(garment)
    rgb = rgb[y:y + box_h, x:x + box_w]
    side = int(max(box_w, box_h) * (1 + 2 * PADDING))
    square = np.zeros((side, side, 3), np.uint8)
    top, left = (side - box_h) // 2, (side - box_w) // 2
    square[top:top + box_h, left:left + box_w] = rgb
    image = Image.fromarray(square)
    if side > OUTPUT_SIDE:
        image = image.resize((OUTPUT_SIDE, OUTPUT_SIDE), Image.LANCZOS)
    return image


def cut_out(image, crop=True, transparent=False):
    """
    Cut the garment out of a photo.

    Args:
        image: the photo as a PIL image (upright, as `read_upload_image` in the API makes it).
        crop: True = the final image (cut to the garment, black background, square).
            False = a preview in the same frame as the photo.
        transparent: only for the preview (crop=False). True = the background is see-through
            (a PNG with an alpha channel, the page shows a checkerboard behind it), False = black.

    Returns:
        A PIL image: the garment on a black background, or on a see-through one for a transparent preview.

    Raises:
        CutoutError: if no garment was found.
    """
    cv2.setRNGSeed(0)                                      # GrabCut starts with random colour clusters: a fixed seed makes the cut-out repeatable
    small = image.convert("RGB")

    small.thumbnail((MAX_SIDE, MAX_SIDE))                  # keeps the proportions
    rgb = np.asarray(small)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)             # OpenCV uses the order blue, green, red

    mask, core = _start_mask(_first_guess(bgr))
    garment = _find_garment(bgr, mask, core)
    if crop:
        return _black_square(rgb, garment)
    if transparent:
        return Image.fromarray(np.dstack([rgb, garment]), "RGBA")   # the garment mask becomes the alpha channel
    return Image.fromarray(rgb * (garment[:, :, None] // 255))
