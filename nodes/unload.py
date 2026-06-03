from ..modules.loader import unload_pipelines


class FL_BerniniR_Unload:
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "unload"
    CATEGORY = "FL/BerniniR"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"anything": ("*", {"default": None})}}

    def unload(self, anything=None):
        del anything
        unload_pipelines()
        status = "Bernini-R pipeline cache cleared."
        return {"ui": {"text": [status]}, "result": (status,)}
