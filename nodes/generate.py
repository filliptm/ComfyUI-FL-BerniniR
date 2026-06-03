from comfy_execution.utils import get_executing_context

from ..modules.case_builder import GUIDANCE_MODES, TASK_TYPES, guidance_for_task, validate_inputs
from ..modules.loader import unload_pipelines
from ..modules.media_io import (
    comfy_image_to_pil_list,
    compact_json,
    load_output_preview,
    make_output_path,
)
from ..modules.progress import BerniniProgress


class FL_BerniniR_Generate:
    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("preview_image", "output_path", "final_prompt", "debug_json")
    FUNCTION = "generate"
    CATEGORY = "FL/BerniniR"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("BERNINI_R_PIPELINE",),
                "task_type": (TASK_TYPES, {"default": "t2i"}),
                "prompt": ("STRING", {"default": "A cinematic portrait of a robot artist in a neon studio.", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "video_path": ("STRING", {"default": "", "multiline": False}),
                "width": ("INT", {"default": 848, "min": 128, "max": 2048, "step": 16}),
                "height": ("INT", {"default": 480, "min": 128, "max": 2048, "step": 16}),
                "num_frames": ("INT", {"default": 1, "min": 1, "max": 241, "step": 4}),
                "fps": ("INT", {"default": 16, "min": 1, "max": 60}),
                "num_inference_steps": ("INT", {"default": 8, "min": 1, "max": 80}),
                "guidance_mode": (GUIDANCE_MODES, {"default": "auto"}),
                "max_image_size": ("INT", {"default": 480, "min": 128, "max": 1280, "step": 16}),
                "seed": ("INT", {"default": 42, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
                "flow_shift": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "omega_V": ("FLOAT", {"default": 1.25, "min": 0.0, "max": 10.0, "step": 0.05}),
                "omega_I": ("FLOAT", {"default": 4.5, "min": 0.0, "max": 10.0, "step": 0.05}),
                "omega_TI": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 10.0, "step": 0.05}),
                "omega_scale": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05}),
                "eta": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05}),
                "momentum": ("FLOAT", {"default": 0.0, "min": -5.0, "max": 5.0, "step": 0.05}),
                "output_format": (["auto", "image", "mp4"], {"default": "auto"}),
                "unload_after_run": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "image": ("IMAGE",),
                "reference_images": ("IMAGE",),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def generate(
        self,
        pipeline,
        task_type,
        prompt,
        negative_prompt,
        video_path,
        width,
        height,
        num_frames,
        fps,
        num_inference_steps,
        guidance_mode,
        max_image_size,
        seed,
        flow_shift,
        omega_V,
        omega_I,
        omega_TI,
        omega_scale,
        eta,
        momentum,
        output_format,
        unload_after_run,
        image=None,
        reference_images=None,
        unique_id=None,
    ):
        progress = BerniniProgress(node_id=self._node_id(unique_id), total=8)
        progress.step("Validate", f"Preparing Bernini-R task {task_type}.", {"task_type": task_type})
        if seed < 0:
            import torch

            seed = int(torch.randint(0, 0x7FFFFFFF, (1,)).item())

        image_list = comfy_image_to_pil_list(image)
        reference_list = comfy_image_to_pil_list(reference_images)
        video_path = video_path.strip()
        validate_inputs(task_type, prompt, len(image_list), len(reference_list), video_path)

        if task_type in ("t2i", "i2i"):
            num_frames = 1
            resolved_format = "image"
        else:
            resolved_format = "mp4" if output_format == "auto" else output_format
        if output_format != "auto":
            resolved_format = output_format

        resolved_guidance = guidance_for_task(task_type, guidance_mode)
        output_path = make_output_path(task_type, resolved_format)
        progress.step("Inputs", f"image={len(image_list)}, references={len(reference_list)}, video={'yes' if video_path else 'no'}.")

        pipe = pipeline["pipeline"]
        source_image = image_list[0] if image_list else None
        progress.step("Generate", f"Running Bernini-R {task_type} at {width}x{height}, frames={num_frames}, steps={num_inference_steps}.")
        result_path = pipe(
            prompt,
            video=video_path or None,
            image=source_image,
            images=reference_list or None,
            output_path=str(output_path),
            system_prompt="",
            neg_prompt=negative_prompt,
            num_frames=num_frames,
            max_image_size=max_image_size,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_mode=resolved_guidance,
            omega_V=omega_V,
            omega_I=omega_I,
            omega_TI=omega_TI,
            omega_scale=omega_scale,
            flow_shift=flow_shift,
            seed=seed,
            fps=fps,
            eta=eta,
            norm_threshold=(50.0, 50.0, 50.0),
            momentum=momentum,
        )
        progress.step("Preview", "Loading preview image.")
        preview = load_output_preview(result_path)

        debug = {
            "task_type": task_type,
            "guidance_mode": resolved_guidance,
            "output_path": str(result_path),
            "model_path": pipeline.get("model_path"),
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fps": fps,
            "num_inference_steps": num_inference_steps,
            "seed": seed,
            "max_image_size": max_image_size,
            "image_count": len(image_list),
            "reference_count": len(reference_list),
            "video_path": video_path,
        }

        if unload_after_run:
            progress.step("Unload", "Clearing Bernini-R pipeline cache.")
            unload_pipelines()

        progress.finish("Done", f"Saved Bernini-R output to {result_path}.")
        debug_json = compact_json(debug)
        return {"ui": {"text": [str(result_path), debug_json]}, "result": (preview, str(result_path), prompt, debug_json)}

    @staticmethod
    def _node_id(unique_id):
        if unique_id is not None:
            return str(unique_id)
        context = get_executing_context()
        if context is not None:
            return str(context.node_id)
        return None
