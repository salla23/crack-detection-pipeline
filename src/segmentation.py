"""
Crack segmentation module.

Uses classical image processing to produce a binary crack mask from a
grayscale road-surface image. No model weights required.

Approach
--------
1. Convert to grayscale and apply CLAHE to normalise local contrast.
2. Frangi vesselness filter (multi-scale ridge detector) highlights thin,
   elongated dark structures — exactly the morphology of surface cracks.
3. Otsu threshold on the vesselness response to get a binary mask.
4. Small spurious blobs are removed by minimum-area filtering.
5. Optional morphological closing to bridge hairline gaps.

The Frangi filter is the right tool here: it suppresses texture and uniform
regions while enhancing structures whose Hessian eigenvalue ratio matches a
"tubular" (elongated, dark) shape at multiple width scales.
"""

import numpy as np
import cv2
from skimage.filters import frangi
from skimage import measure
from skimage.morphology import binary_closing, disk


def segment_cracks(
    image_bgr: np.ndarray,
    sigmas=(1, 2, 3),
    black_ridges: bool = True,
    frangi_beta: float = 0.5,
    frangi_gamma: float = 15,
    min_blob_area: int = 30,
    closing_radius: int = 1,
) -> np.ndarray:
    """
    Return a boolean crack mask (True = crack pixel) for a BGR image.

    Parameters
    ----------
    image_bgr : np.ndarray
        Input image in BGR uint8 format (as returned by cv2.imread).
    sigmas : tuple of float
        Scales (in pixels) at which the Frangi filter is evaluated.
        Should span the expected crack width range.
    black_ridges : bool
        True for dark cracks on lighter road surface (typical road-surface cracks).
    frangi_beta : float
        Frangi filter beta parameter (blobness suppression). 0.5 is standard.
    frangi_gamma : float
        Frangi filter gamma parameter (background suppression).
        Higher = less background; lower = more sensitive.
    min_blob_area : int
        Connected components smaller than this are removed as noise.
    closing_radius : int
        Morphological closing radius to bridge tiny gaps.

    Returns
    -------
    np.ndarray of bool, same H×W as input.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # CLAHE: normalise local contrast so dark cracks appear consistently
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Frangi multi-scale ridge filter
    vessel = frangi(
        enhanced.astype(np.float64) / 255.0,
        sigmas=sigmas,
        beta=frangi_beta,
        gamma=frangi_gamma,
        black_ridges=black_ridges,
    )

    # Otsu threshold on the vesselness response
    vessel_uint8 = (vessel / (vessel.max() + 1e-12) * 255).astype(np.uint8)
    _, binary = cv2.threshold(vessel_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = binary.astype(bool)

    if closing_radius > 0:
        binary = binary_closing(binary, disk(closing_radius))

    # Remove small noise blobs
    labeled = measure.label(binary, background=0)
    rprops = measure.regionprops(labeled)
    for rp in rprops:
        if rp.area < min_blob_area:
            binary[(rp.coords[:, 0], rp.coords[:, 1])] = False

    return binary.astype(bool)
