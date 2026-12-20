"""Document boundary detection, perspective correction, and image enhancement.

The public interface is :func:`scan_document`: it accepts an OpenCV BGR image
and returns the scanner contract used by the processing pipeline. OpenCV is
imported lazily so importing the package does not fail until the feature is
actually used.
"""

from __future__ import annotations

from typing import Any

import numpy as np


# Keep boundary detection independent from page resolution. These values work
# for phone photos and the smaller synthetic documents in samples/synthetic/.
_MIN_PAGE_AREA_RATIO = 0.10
_MAX_DESKEW_ANGLE = 15.0


def _cv2():
    """Import OpenCV only when scanning is requested."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "OpenCV is required for document preprocessing. Install the project "
            "requirements (opencv-python-headless)."
        ) from exc
    return cv2


def _validate_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array in OpenCV BGR format")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if image.ndim == 2:
        return np.ascontiguousarray(image)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("image must be grayscale, BGR, or BGRA")
    return np.ascontiguousarray(image)


def _to_bgr(image: np.ndarray, cv2: Any) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def _order_corners(points: np.ndarray) -> np.ndarray:
    """Return four points in top-left, top-right, bottom-right, bottom-left order."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)  # y - x
    ordered = np.empty((4, 2), dtype=np.float32)
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]
    return ordered


def _find_document_contour(edges: np.ndarray, image_area: int, cv2: Any):
    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    min_area = image_area * _MIN_PAGE_AREA_RATIO
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            # Remaining contours are no larger because the list is sorted.
            break
        perimeter = cv2.arcLength(contour, True)
        for epsilon_ratio in (0.02, 0.03, 0.04, 0.05):
            polygon = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True)
            if len(polygon) == 4 and cv2.isContourConvex(polygon):
                return contour, _order_corners(polygon.reshape(4, 2))
    return None, None


def _warp_perspective(image: np.ndarray, corners: np.ndarray, cv2: Any) -> np.ndarray:
    top_left, top_right, bottom_right, bottom_left = corners
    width = int(round(max(
        np.linalg.norm(bottom_right - bottom_left),
        np.linalg.norm(top_right - top_left),
    )))
    height = int(round(max(
        np.linalg.norm(top_right - bottom_right),
        np.linalg.norm(top_left - bottom_left),
    )))
    width, height = max(width, 1), max(height, 1)
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    return cv2.warpPerspective(image, transform, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def _estimate_skew_angle(image: np.ndarray, cv2: Any) -> float:
    """Estimate small residual text-line skew; ignore steep page/table edges."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150)
    min_line_length = max(30, min(image.shape[:2]) // 8)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                            minLineLength=min_line_length, maxLineGap=12)
    lines = np.asarray(lines)
    if lines.size == 0:
        return 0.0
    lines = lines.reshape(-1, 4)
    angles = []
    for line in lines:
        x1, y1, x2, y2 = (int(value) for value in line)
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if -_MAX_DESKEW_ANGLE <= angle <= _MAX_DESKEW_ANGLE:
            length = float(np.hypot(x2 - x1, y2 - y1))
            angles.append((angle, length))
    if not angles:
        return 0.0
    # A weighted median is resistant to many short, noisy edge segments.
    angles.sort(key=lambda item: item[0])
    halfway = sum(weight for _, weight in angles) / 2
    accumulated = 0.0
    for angle, weight in angles:
        accumulated += weight
        if accumulated >= halfway:
            return angle
    return 0.0


def _deskew(image: np.ndarray, cv2: Any) -> np.ndarray:
    angle = _estimate_skew_angle(image, cv2)
    if abs(angle) < 0.15:
        return image.copy()
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    out_width = int(round(height * sine + width * cosine))
    out_height = int(round(height * cosine + width * sine))
    matrix[0, 2] += out_width / 2.0 - center[0]
    matrix[1, 2] += out_height / 2.0 - center[1]
    return cv2.warpAffine(image, matrix, (out_width, out_height),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _enhance_variants(image: np.ndarray, cv2: Any) -> dict[str, np.ndarray]:
    """Create a sharp contrast candidate and an adaptive-threshold candidate."""
    # Use a light denoise first: aggressive denoising can erase thin characters
    # in phone photos. The unsharp mask restores crisp edges after CLAHE.
    denoised = cv2.fastNlMeansDenoisingColored(image, None, 3, 3, 7, 15)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    luminance, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = cv2.cvtColor(cv2.merge((clahe.apply(luminance), a_channel, b_channel)),
                            cv2.COLOR_LAB2BGR)
    blurred = cv2.GaussianBlur(contrast, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(contrast, 1.35, blurred, -0.35, 0)
    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    block_size = min(31, min(gray.shape[:2]))
    if block_size % 2 == 0:
        block_size -= 1
    if block_size < 3:
        threshold = cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY)
    else:
        threshold = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, block_size, 11)
    return {"clahe": sharp, "adaptive_threshold": threshold}


def scan_document(image: np.ndarray) -> dict:
    """Find and flatten a document, then return cleaned OCR-ready images.

    Args:
        image: A non-empty grayscale, BGR, or BGRA NumPy image. Color images
            are interpreted using OpenCV's BGR channel order.

    Returns:
        A dictionary with the agreed fields ``corners``, ``warped``,
        ``enhanced``, and ``debug``. ``corners`` is ``None`` when no credible
        four-sided page boundary is found. ``enhanced_variants`` additionally
        exposes the CLAHE and adaptive-threshold candidates for OCR comparison.
        Debug images are arrays, not encoded strings; the API can encode them.
    """
    cv2 = _cv2()
    source = _to_bgr(_validate_image(image), cv2)
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=2)

    contour, corners = _find_document_contour(edges, source.shape[0] * source.shape[1], cv2)
    contour_debug = source.copy()
    if contour is None:
        corners_out = None
        warped = source.copy()
    else:
        corners_out = [[int(round(x)), int(round(y))] for x, y in corners]
        cv2.drawContours(contour_debug, [contour], -1, (0, 200, 0), 3)
        cv2.polylines(contour_debug, [corners.astype(np.int32)], True, (0, 0, 255), 3)
        warped = _warp_perspective(source, corners, cv2)

    deskewed = _deskew(warped, cv2)
    variants = _enhance_variants(deskewed, cv2)
    return {
        "corners": corners_out,
        "warped": warped,
        "enhanced": variants["clahe"],
        "enhanced_variants": variants,
        "debug": {"edges": edges, "contour": contour_debug},
    }
