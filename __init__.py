"""comfyui-scail2-chunked: drift-free SCAIL-2 long-video node.

Generates long SCAIL-2 video as independent 81-frame windows anchored only on the
reference image (no previous-frame feedback), so it does not degrade over time the
way WanSCAILInfinity does.
"""

from .nodes_scail_chunked import comfy_entrypoint

__all__ = ["comfy_entrypoint"]
