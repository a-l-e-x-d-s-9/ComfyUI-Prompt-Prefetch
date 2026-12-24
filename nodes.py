import json
import os
from pathlib import Path
import time

from aiohttp import web
import comfy.model_management
import nodes as comfy_nodes
from server import PromptServer

from .planning import PROMPT_NODE, Planner, PlanningError, fingerprint
from .provider import generate
from .worker import PrefetchWorker


def resolve_queued_outputs(node, *, client_id, node_id):
    node_class = comfy_nodes.NODE_CLASS_MAPPINGS.get(node["class_type"])
    prepare = getattr(node_class, "PREPARE_QUEUED_OUTPUTS", None)
    if prepare is None:
        return None
    return prepare(node, client_id=client_id, node_id=node_id)


server = PromptServer.instance
planner = Planner(resolve_queued_outputs)
worker = PrefetchWorker(server.prompt_queue.get_current_queue_volatile, generate)


def prepare_prompt(data):
    graph = data.get("prompt", {})
    if not any(node.get("class_type") == PROMPT_NODE for node in graph.values()):
        return data
    partial = data.get("partial_execution_targets")
    outputs = [key for key, node in graph.items()
               if getattr(comfy_nodes.NODE_CLASS_MAPPINGS.get(node.get("class_type")), "OUTPUT_NODE", False)
               and (partial is None or key in partial)]
    try:
        data["prompt"] = planner.prepare(graph, str(data.get("client_id", "api")), outputs)
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        # on_prompt_handler exceptions are swallowed by ComfyUI. Make preparation
        # failures explicit in the opted-in node instead of running a wrong image.
        message = (str(exc) if isinstance(exc, PlanningError) else
                   "Could not resolve the queued image or prompt. Use a readable image path "
                   "and inputs that are available when the job is queued.")
        for node in graph.values():
            if node.get("class_type") == PROMPT_NODE:
                node["inputs"]["request_json"] = json.dumps({"error": message})
    return data


server.add_on_prompt_handler(prepare_prompt)
worker.start()


@server.routes.get("/prompt_prefetch/status")
async def prefetch_status(request):
    return web.json_response(worker.status())


class NBPromptPrefetch:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image_path": ("STRING", {"forceInput": True}),
            "endpoint_profile": ("STRING", {"default": "default"}),
            "model": ("STRING", {"default": ""}),
            "system_message": ("STRING", {"default": "", "multiline": True}),
            "user_input": ("STRING", {"default": "", "multiline": True}),
            "temperature": ("FLOAT", {"default": 0.8, "min": 0, "max": 2, "step": 0.05}),
            "reasoning": (["default", "none", "minimal", "low", "medium", "high"],),
            "max_tokens": ("INT", {"default": 0, "min": 0, "max": 262144}),
            "top_p": ("FLOAT", {"default": 1.0, "min": 0, "max": 1, "step": 0.01}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff,
                             "control_after_generate": True}),
            "max_retries": ("INT", {"default": 2, "min": 0, "max": 10}),
        }, "optional": {"request_json": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN", "STRING")
    RETURN_NAMES = ("response", "thinking", "success", "status")
    FUNCTION = "get_prompt"
    CATEGORY = "Prompt Prefetch"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def get_prompt(self, image_path, request_json="", **kwargs):
        if not request_json:
            raise RuntimeError("Queue this workflow through ComfyUI's /prompt endpoint to enable prefetch.")
        request = json.loads(request_json)
        if "error" in request:
            raise RuntimeError(request["error"])
        if os.path.abspath(image_path) != request["image_path"]:
            raise RuntimeError("The image path changed after submission. Queue this job again.")
        result = worker.wait(request["token"], comfy.model_management.throw_exception_if_processing_interrupted)
        try:
            image_changed = fingerprint(request["image_path"]) != request["image_fingerprint"]
        except OSError:
            image_changed = True
        if image_changed:
            raise RuntimeError("Queued image changed. Queue this job again.")
        return (result["response"], result.get("thinking", ""), True, "ready")


class NBResolvedImageQueue:
    """Allow replay of jobs saved by earlier versions of Prompt Prefetch."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image_path": ("STRING", {"default": ""}),
                             "image_count": ("INT", {"default": 1}),
                             "current_index": ("INT", {"default": 0})},
                "optional": {"image_fingerprint": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING", "STRING", "INT", "FLOAT", "INT")
    RETURN_NAMES = ("image_path", "file_name", "image_count", "progress", "current_index")
    FUNCTION = "run"
    CATEGORY = "Prompt Prefetch/Internal"

    @classmethod
    def PREPARE_QUEUED_OUTPUTS(cls, node, *, client_id, node_id):
        return cls.outputs(**node["inputs"])

    @staticmethod
    def outputs(image_path, image_count, current_index, image_fingerprint=""):
        if image_fingerprint and fingerprint(image_path) != json.loads(image_fingerprint):
            raise PlanningError("Queued image changed. Queue this job again.")
        return (image_path, Path(image_path).stem, image_count, (current_index + 1) / image_count, current_index)

    def run(self, image_path, image_count, current_index, image_fingerprint=""):
        return {"result": self.outputs(image_path, image_count, current_index, image_fingerprint),
                "ui": {"image_count": (image_count,), "queue_count": (image_count,),
                       "start_at": (current_index,)}}


class NBPrefetchTestRender:
    """Output for CPU-only integration checks; never loads a video model."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prompt": ("STRING", {"forceInput": True}),
                             "seconds": ("FLOAT", {"default": 5, "min": 0, "max": 300})}}

    RETURN_TYPES = ()
    FUNCTION = "render"
    OUTPUT_NODE = True
    CATEGORY = "Prompt Prefetch/Testing"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def render(self, prompt, seconds):
        start = time.time()
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            comfy.model_management.throw_exception_if_processing_interrupted()
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        return {"ui": {"text": [prompt], "render_started": [start], "render_finished": [time.time()]}}


NODE_CLASS_MAPPINGS = {PROMPT_NODE: NBPromptPrefetch, "NBResolvedImageQueue": NBResolvedImageQueue,
                       "NBPrefetchTestRender": NBPrefetchTestRender}
NODE_DISPLAY_NAME_MAPPINGS = {PROMPT_NODE: "Prefetched LLM Prompt", "NBResolvedImageQueue": "Queued Image Snapshot (internal)",
                               "NBPrefetchTestRender": "Prefetch Test Render (no GPU)"}
