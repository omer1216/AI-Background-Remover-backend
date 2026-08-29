import os, uuid, asyncio
from datetime import datetime, timezone
from fastapi import APIRouter, Form, HTTPException, Depends
from fastapi.responses import JSONResponse
from services.database  import get_collection
from services.shadow    import apply_shadow_and_light
from services.auth      import get_current_user
from services.quota     import check_and_increment_quota
from services.storage   import save_file
from services.tracking  import track_usage, track_action
from models.user        import UserOut

router = APIRouter(tags=["Shadow & Light Synthesis"])

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Parameter bounds -------------------------------------------------------
ANGLE_MIN, ANGLE_MAX           = 0.0,  360.0
ELEVATION_MIN, ELEVATION_MAX   = 0.0,   90.0
OPACITY_MIN, OPACITY_MAX       = 0.0,    1.0
BLUR_MIN,   BLUR_MAX           = 1,     80
RIM_MIN,    RIM_MAX            = 0.0,    1.0


@router.post("/shadow")
async def shadow_endpoint(
    fg_filename:     str   = Form(...),
    light_angle:     float = Form(135.0),
    light_elevation: float = Form(45.0),
    light_color:     str   = Form("#ffffff"),
    shadow_opacity:  float = Form(0.60),
    shadow_blur:     int   = Form(18),
    shadow_offset_x: int   = Form(None),
    shadow_offset_y: int   = Form(None),
    contact_shadow:  bool  = Form(True),
    cast_shadow:     bool  = Form(True),
    rim_light:       bool  = Form(True),
    rim_intensity:   float = Form(0.40),
    current_user:    UserOut = Depends(get_current_user),
):
    """
    Apply AI Shadows & Light Source Synthesis to an existing foreground image.

    The foreground must already be in the server's output directory (i.e. the
    result of a background-removal step).  All shadow and light parameters are
    optional — sensible defaults produce good-looking results out of the box.

    Returns JSON with `result_id`, `output_filename`, `download_url`, and
    `image_meta` (width × height).
    """
    await check_and_increment_quota(current_user.user_id)

    # -- Validate foreground file --------------------------------------------
    safe_fg = os.path.basename(fg_filename)
    fg_path = os.path.join(OUTPUT_DIR, safe_fg)
    if not os.path.isfile(fg_path):
        raise HTTPException(status_code=404, detail=f"Foreground file '{safe_fg}' not found.")

    # -- Validate + clamp numeric parameters ---------------------------------
    light_angle     = max(ANGLE_MIN,     min(ANGLE_MAX,     light_angle))
    light_elevation = max(ELEVATION_MIN, min(ELEVATION_MAX, light_elevation))
    shadow_opacity  = max(OPACITY_MIN,   min(OPACITY_MAX,   shadow_opacity))
    shadow_blur     = max(BLUR_MIN,      min(BLUR_MAX,      shadow_blur))
    rim_intensity   = max(RIM_MIN,       min(RIM_MAX,       rim_intensity))

    # Basic hex colour sanity check
    if not light_color.startswith("#") or len(light_color.lstrip("#")) not in (3, 6):
        raise HTTPException(status_code=400, detail="light_color must be a CSS hex colour, e.g. '#ffffff'.")

    # -- Prepare output path -------------------------------------------------
    result_id       = str(uuid.uuid4())
    output_filename = f"{result_id}_shadow.png"
    output_path     = os.path.join(OUTPUT_DIR, output_filename)

    # -- Run synthesis in thread pool (CPU-bound) ----------------------------
    try:
        loop = asyncio.get_event_loop()
        image_meta = await loop.run_in_executor(
            None,
            lambda: apply_shadow_and_light(
                foreground_path=fg_path,
                output_path=output_path,
                light_angle=light_angle,
                light_elevation=light_elevation,
                light_color=light_color,
                shadow_opacity=shadow_opacity,
                shadow_blur=shadow_blur,
                shadow_offset_x=shadow_offset_x,
                shadow_offset_y=shadow_offset_y,
                contact_shadow=contact_shadow,
                cast_shadow=cast_shadow,
                rim_light=rim_light,
                rim_intensity=rim_intensity,
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Shadow synthesis failed: {exc}")

    # -- Persist to cloud / local storage ------------------------------------
    download_url = await save_file(output_path, output_filename)

    # -- Audit log -----------------------------------------------------------
    try:
        collection = get_collection("shadow_history")
        await collection.insert_one({
            "result_id":       result_id,
            "user_id":         current_user.user_id,
            "fg_filename":     safe_fg,
            "output_filename": output_filename,
            "download_url":    download_url,
            "settings": {
                "light_angle":     light_angle,
                "light_elevation": light_elevation,
                "light_color":     light_color,
                "shadow_opacity":  shadow_opacity,
                "shadow_blur":     shadow_blur,
                "shadow_offset_x": shadow_offset_x,
                "shadow_offset_y": shadow_offset_y,
                "contact_shadow":  contact_shadow,
                "cast_shadow":     cast_shadow,
                "rim_light":       rim_light,
                "rim_intensity":   rim_intensity,
            },
            "image_meta": image_meta,
            "created_at": datetime.now(timezone.utc),
        })
    except Exception:
        pass  # Non-fatal — don't let a DB write block the response

    # -- Usage tracking ------------------------------------------------------
    await track_usage(
        user_id=current_user.user_id,
        feature="shadow",
        image_id=result_id,
        metadata={
            "contact_shadow": contact_shadow,
            "cast_shadow":    cast_shadow,
            "rim_light":      rim_light,
        },
    )
    await track_action(
        user_id=current_user.user_id,
        image_id=result_id,
        action_type="shadow",
        suggestion=(
            f"Applied shadow synthesis — angle={light_angle}°, "
            f"elevation={light_elevation}°, color={light_color}"
        ),
        applied=True,
    )

    return JSONResponse({
        "result_id":       result_id,
        "output_filename": output_filename,
        "download_url":    download_url,
        "image_meta":      image_meta,
    })
