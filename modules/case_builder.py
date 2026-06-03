TASK_TYPES = ["t2i", "i2i", "t2v", "v2v", "mv2v", "r2v", "rv2v", "ads2v"]
GUIDANCE_MODES = ["auto", "rv2v", "v2v", "v2v_chain", "t2v", "r2v_apg", "v2v_apg", "t2v_apg"]


def guidance_for_task(task_type, guidance_mode):
    if guidance_mode != "auto":
        return guidance_mode
    if task_type in ("t2i", "t2v"):
        return "t2v"
    if task_type in ("i2i", "v2v", "mv2v", "ads2v"):
        return "v2v"
    if task_type == "r2v":
        return "r2v_apg"
    return "rv2v"


def validate_inputs(task_type, prompt, image_count, reference_count, video_path):
    if not prompt.strip():
        raise ValueError("Bernini-R prompt is required.")
    if task_type == "i2i" and image_count < 1:
        raise ValueError("i2i requires an image input.")
    if task_type in ("v2v", "mv2v", "ads2v") and not video_path:
        raise ValueError(f"{task_type} requires video_path.")
    if task_type == "r2v" and reference_count < 1:
        raise ValueError("r2v requires reference_images.")
    if task_type == "rv2v":
        if not video_path:
            raise ValueError("rv2v requires video_path.")
        if reference_count < 1:
            raise ValueError("rv2v requires reference_images.")
