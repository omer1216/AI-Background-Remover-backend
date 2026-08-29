"""
AI Shadows & Light Source Synthesis Service
============================================

Generates three complementary lighting effects that seamlessly blend a
foreground subject (RGBA PNG with transparent background) onto any canvas:

  1. Contact Shadow  — soft ground-contact shadow directly beneath the subject.
  2. Cast Shadow     — elongated, directional shadow cast by the light source.
  3. Rim Light       — coloured edge highlight keyed to the light direction.

All processing is done with Pillow, NumPy, and OpenCV — fully deterministic,
no external AI API required.

Typical call
------------
    from services.shadow import apply_shadow_and_light

    meta = apply_shadow_and_light(
        foreground_path="output/abc_removed.png",
        output_path="output/abc_shadow.png",
        light_angle=135,
        light_elevation=45,
        light_color="#ffffff",
        shadow_opacity=0.65,
        shadow_blur=18,
        contact_shadow=True,
        cast_shadow=True,
        rim_light=True,
        rim_intensity=0.45,
    )
    # meta == {"width": W, "height": H}
"""

from __future__ import annotations

import math
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageFilter


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_hex(hex_color: str) -> Tuple[int, int, int]:
    """Convert a CSS hex colour string (#RGB / #RRGGBB) to an (R, G, B) tuple."""
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        raise ValueError(f"Invalid hex colour: {hex_color!r}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _alpha_to_mask(fg: Image.Image) -> np.ndarray:
    """
    Extract the alpha channel from an RGBA image as a float32 array in [0, 1].
    Returns a 2-D array of shape (H, W).
    """
    if fg.mode != "RGBA":
        fg = fg.convert("RGBA")
    return np.array(fg.split()[3], dtype=np.float32) / 255.0


def _angle_to_direction(angle_deg: float, elevation_deg: float) -> Tuple[float, float, float]:
    """
    Convert light angle + elevation to a normalised direction vector (dx, dy, dz).

    Convention:
      angle=0   → light from the right  (dx=+1)
      angle=90  → light from the top    (dy=-1)
      angle=180 → light from the left   (dx=-1)
      angle=270 → light from the bottom (dy=+1)
    """
    rad   = math.radians(angle_deg)
    el    = math.radians(max(0.0, min(90.0, elevation_deg)))
    cos_e = math.cos(el)
    dx    =  math.cos(rad) * cos_e
    dy    = -math.sin(rad) * cos_e
    dz    =  math.sin(el)
    length = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
    return dx / length, dy / length, dz / length


# ---------------------------------------------------------------------------
# Effect 1 — Contact Shadow
# ---------------------------------------------------------------------------

def _make_contact_shadow(
    alpha: np.ndarray,
    blur_radius: int,
    opacity: float,
    offset_x: int,
    offset_y: int,
) -> np.ndarray:
    """
    Build a soft contact shadow beneath the subject.

    Strategy:
      • Slightly dilate the alpha mask so the shadow peeks out from under edges.
      • Gaussian-blur heavily to create the soft penumbra.
      • Shift by (offset_x, offset_y) so the shadow falls "on the ground".
      • Return an RGBA array (H, W, 4) with black pixels at the shadow positions.
    """
    h, w = alpha.shape

    # Dilate to widen the shadow footprint
    kernel_size = max(3, blur_radius // 2 * 2 + 1)   # must be odd
    kernel      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated     = cv2.dilate((alpha * 255).astype(np.uint8), kernel, iterations=2)

    # Gaussian blur
    ksize = blur_radius * 2 + 1
    blurred = cv2.GaussianBlur(dilated, (ksize, ksize), 0).astype(np.float32) / 255.0

    # Depth gradient — shadow fades the further from the bottom of the subject
    ys = np.linspace(0, 1, h, dtype=np.float32)[:, np.newaxis]   # (H, 1)
    gradient = ys  # stronger shadow near the bottom
    blurred *= gradient

    # Apply global opacity
    shadow_alpha = (blurred * opacity * 255).clip(0, 255).astype(np.uint8)

    # Build RGBA — black shadow
    shadow = np.zeros((h, w, 4), dtype=np.uint8)
    shadow[..., 3] = shadow_alpha

    # Shift shadow
    M = np.float32([[1, 0, offset_x], [0, 1, offset_y]])
    shadow[..., 3] = cv2.warpAffine(shadow[..., 3], M, (w, h))

    return shadow


# ---------------------------------------------------------------------------
# Effect 2 — Cast Shadow
# ---------------------------------------------------------------------------

def _make_cast_shadow(
    alpha: np.ndarray,
    angle_deg: float,
    elevation_deg: float,
    blur_radius: int,
    opacity: float,
) -> np.ndarray:
    """
    Build a directional cast shadow by shearing the alpha mask.

    The shear direction is the opposite of the light direction projected onto
    the image plane.  Lower elevation → longer shadow.
    """
    h, w = alpha.shape

    # Shadow length scales inversely with elevation (more horizontal = longer)
    el_rad  = math.radians(max(1.0, min(89.0, elevation_deg)))
    length  = min(max(h, w) * 0.8, (1.0 / math.tan(el_rad)) * (h * 0.4))

    # Direction the shadow falls (opposite to light)
    rad  = math.radians(angle_deg + 180.0)
    dx   = math.cos(rad) * length
    dy   = -math.sin(rad) * length   # image y-axis is inverted

    # Build shear transform: translate bottom of subject by (dx, dy)
    # We use a perspective-like warp: pixels higher in the image get more shift
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([
        [dx,     dy],
        [w + dx, dy],
        [w,      h],
        [0,      h],
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    alpha_u8  = (alpha * 255).astype(np.uint8)
    sheared   = cv2.warpPerspective(alpha_u8, M, (w, h))

    # Blur
    ksize   = blur_radius * 2 + 1
    blurred = cv2.GaussianBlur(sheared, (ksize, ksize), 0).astype(np.float32) / 255.0

    # Distance-based falloff — shadow fades toward its tip
    # Compute a simple linear fade from the subject bottom edge outward
    ys = np.linspace(1, 0, h, dtype=np.float32)[:, np.newaxis]
    blurred *= ys

    shadow_alpha = (blurred * opacity * 255).clip(0, 255).astype(np.uint8)

    shadow = np.zeros((h, w, 4), dtype=np.uint8)
    shadow[..., 3] = shadow_alpha
    return shadow


# ---------------------------------------------------------------------------
# Effect 3 — Rim Light
# ---------------------------------------------------------------------------

def _make_rim_light(
    fg_rgba: np.ndarray,
    alpha: np.ndarray,
    angle_deg: float,
    light_rgb: Tuple[int, int, int],
    intensity: float,
) -> np.ndarray:
    """
    Add a coloured rim-light highlight along the subject's edge that faces the light.

    Strategy:
      • Detect the subject's silhouette edges (Canny on alpha).
      • For each edge pixel compute how much it faces the light direction
        (dot product of the local surface normal with the light vector).
      • Colour the edge pixels by the light colour at that intensity.
      • Return as an RGBA array blended in screen mode.
    """
    h, w = alpha.shape

    # Edge detection on the alpha mask
    alpha_u8 = (alpha * 255).clip(0, 255).astype(np.uint8)
    edges    = cv2.Canny(alpha_u8, 30, 100)  # (H, W) uint8

    # Compute per-pixel surface normals from the alpha gradient
    # Sobel gives the gradient direction of the mask boundary
    gx = cv2.Sobel(alpha_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(alpha_u8, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) + 1e-6
    nx  = gx / mag   # normalised gradient x
    ny  = gy / mag   # normalised gradient y

    # Light direction projected onto image plane (normalised)
    rad = math.radians(angle_deg)
    lx  =  math.cos(rad)
    ly  = -math.sin(rad)   # image y is inverted

    # Facing factor — dot product, clamped to [0, 1]
    facing = (nx * lx + ny * ly).clip(0, 1)

    # Blend rim light only on subject edges
    edge_mask = (edges > 0).astype(np.float32)
    rim_alpha = (facing * edge_mask * intensity * 255).clip(0, 255).astype(np.uint8)

    # Soft-blur the rim for a more natural glow
    rim_alpha = cv2.GaussianBlur(rim_alpha, (5, 5), 0)

    r, g, b = light_rgb
    rim = np.zeros((h, w, 4), dtype=np.uint8)
    rim[..., 0] = r
    rim[..., 1] = g
    rim[..., 2] = b
    rim[..., 3] = rim_alpha

    return rim


# ---------------------------------------------------------------------------
# Compositing helpers
# ---------------------------------------------------------------------------

def _composite_layers(base: Image.Image, layer_rgba: np.ndarray) -> Image.Image:
    """
    Alpha-composite a NumPy RGBA layer (H, W, 4) onto a Pillow RGBA Image.
    The layer is placed underneath the base so the subject always sits on top.
    """
    layer_pil = Image.fromarray(layer_rgba, "RGBA")
    result    = Image.alpha_composite(layer_pil, base)
    return result


def _screen_blend(base: Image.Image, layer_rgba: np.ndarray) -> Image.Image:
    """
    Screen-blend an RGBA layer on top of the base (for rim light).

    Screen formula per channel: 1 - (1 - A) * (1 - B)
    Only applied within the layer's alpha footprint.
    """
    base_arr  = np.array(base, dtype=np.float32)          # (H, W, 4)
    layer_arr = layer_rgba.astype(np.float32)

    # Normalise to [0,1]
    b = base_arr  / 255.0
    l = layer_arr / 255.0

    alpha_l = l[..., 3:4]   # broadcast mask

    rgb_screen = 1.0 - (1.0 - b[..., :3]) * (1.0 - l[..., :3])
    rgb_out    = b[..., :3] * (1.0 - alpha_l) + rgb_screen * alpha_l

    out_arr = np.zeros_like(base_arr)
    out_arr[..., :3] = (rgb_out * 255).clip(0, 255)
    out_arr[...,  3] = base_arr[..., 3]   # preserve original alpha

    return Image.fromarray(out_arr.astype(np.uint8), "RGBA")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def apply_shadow_and_light(
    foreground_path: str,
    output_path: str,
    # Light source
    light_angle: float = 135.0,
    light_elevation: float = 45.0,
    light_color: str = "#ffffff",
    # Shadow shared settings
    shadow_opacity: float = 0.60,
    shadow_blur: int = 18,
    shadow_offset_x: int | None = None,
    shadow_offset_y: int | None = None,
    # Feature toggles
    contact_shadow: bool = True,
    cast_shadow: bool = True,
    rim_light: bool = True,
    rim_intensity: float = 0.40,
) -> dict:
    """
    Synthesise contact shadows, cast shadows, and rim-light highlights for
    an RGBA foreground image and save the composited result.

    Args:
        foreground_path:  RGBA PNG with transparent background (the subject).
        output_path:      Destination path for the composited PNG.
        light_angle:      Light azimuth in degrees (0=right, 90=top, 180=left, 270=bottom).
        light_elevation:  Light elevation above the horizon (0–90°). Lower → longer cast shadow.
        light_color:      CSS hex colour of the rim light (e.g. "#fff4e0" for warm sun).
        shadow_opacity:   Global opacity for shadow layers (0.0–1.0).
        shadow_blur:      Gaussian blur radius in pixels for shadow softness.
        shadow_offset_x:  Manual X offset for the contact shadow (default: auto from angle).
        shadow_offset_y:  Manual Y offset for the contact shadow (default: auto from angle).
        contact_shadow:   Whether to render a soft contact shadow.
        cast_shadow:      Whether to render a directional cast shadow.
        rim_light:        Whether to render a rim-light highlight.
        rim_intensity:    Rim-light brightness multiplier (0.0–1.0).

    Returns:
        dict with ``width`` and ``height`` of the output image.
    """
    # -- Load foreground -------------------------------------------------------
    fg = Image.open(foreground_path).convert("RGBA")
    w, h = fg.size
    alpha = _alpha_to_mask(fg)          # float32 (H, W)  in [0, 1]
    fg_arr = np.array(fg)               # uint8  (H, W, 4)

    # -- Determine light vector ------------------------------------------------
    dx, dy, _ = _angle_to_direction(light_angle, light_elevation)

    # Auto offset: shadow falls opposite to the light direction
    if shadow_offset_x is None:
        shadow_offset_x = int(-dx * shadow_blur * 0.8)
    if shadow_offset_y is None:
        shadow_offset_y = int(-dy * shadow_blur * 0.8)

    # -- Parse light colour ---------------------------------------------------
    light_rgb = _parse_hex(light_color)

    # -- Build each layer and composite ---------------------------------------
    # Start with a fully transparent canvas (shadows will appear on it)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    # 1. Cast shadow (furthest back)
    if cast_shadow:
        cast_arr = _make_cast_shadow(
            alpha=alpha,
            angle_deg=light_angle,
            elevation_deg=light_elevation,
            blur_radius=shadow_blur,
            opacity=shadow_opacity * 0.8,   # slightly softer than contact
        )
        canvas = _composite_layers(canvas, cast_arr)   # adds behind existing canvas

    # 2. Contact shadow (closer to subject)
    if contact_shadow:
        contact_arr = _make_contact_shadow(
            alpha=alpha,
            blur_radius=max(4, shadow_blur // 2),
            opacity=shadow_opacity,
            offset_x=shadow_offset_x,
            offset_y=shadow_offset_y,
        )
        canvas = _composite_layers(canvas, contact_arr)

    # 3. Composite subject on top of all shadows
    canvas = Image.alpha_composite(canvas, fg)

    # 4. Rim light (applied as screen blend on top)
    if rim_light:
        rim_arr = _make_rim_light(
            fg_rgba=fg_arr,
            alpha=alpha,
            angle_deg=light_angle,
            light_rgb=light_rgb,
            intensity=rim_intensity,
        )
        canvas = _screen_blend(canvas, rim_arr)

    # -- Save -----------------------------------------------------------------
    canvas.save(output_path, format="PNG")

    return {"width": w, "height": h}
