"""Frame processing: threshold, grayscale, and color modes."""

import cv2
import numpy as np


def process_frame(
    frame: np.ndarray,
    style: str = "bw",
    threshold: int | None = None,
) -> np.ndarray:
    """Process a frame according to the given style.

    Args:
        frame: Input BGR frame (H x W x 3).
        style: One of "bw", "gray", "color". @default "bw"
        threshold: B&W threshold (0-255), used only with style="bw".
            When None, Otsu's method picks the optimal threshold per-frame.
            @default None

    Returns:
        Processed frame:
        - "bw": single-channel uint8 with only 0 and 255 values
        - "gray": single-channel uint8 grayscale
        - "color": 3-channel uint8 BGR (passthrough)

    Raises:
        ValueError: If style is not one of "bw", "gray", "color".
    """
    if style == "bw":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if threshold is None:
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        return binary

    if style == "gray":
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    if style == "color":
        return frame.copy()

    raise ValueError(
        f"Unknown style '{style}'. Must be one of: bw, gray, color"
    )
