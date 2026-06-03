from ..modules.loader import load_pipeline
from ..modules.model_paths import MODEL_NAME


class FL_BerniniR_Loader:
    RETURN_TYPES = ("BERNINI_R_PIPELINE",)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "load"
    CATEGORY = "FL/BerniniR"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_variant": ([MODEL_NAME], {"default": MODEL_NAME}),
                "model_path_override": ("STRING", {"default": "", "multiline": False}),
                "download_if_missing": ("BOOLEAN", {"default": False}),
                "dtype": (["bfloat16", "float16", "float32"], {"default": "bfloat16"}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
                "use_unipc": ("BOOLEAN", {"default": True}),
                "use_src_tgt_id": ("BOOLEAN", {"default": True}),
                "force_reload": ("BOOLEAN", {"default": False}),
            }
        }

    def load(self, model_variant, model_path_override, download_if_missing, dtype, device, use_unipc, use_src_tgt_id, force_reload):
        del model_variant
        bundle = load_pipeline(
            model_path_override=model_path_override,
            dtype=dtype,
            device=device,
            download_if_missing=download_if_missing,
            force_reload=force_reload,
            use_unipc=use_unipc,
            use_src_tgt_id=use_src_tgt_id,
        )
        return (bundle,)
