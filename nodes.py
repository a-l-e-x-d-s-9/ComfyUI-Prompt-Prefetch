import json
from pathlib import Path
import sys
import time

from aiohttp import web
import comfy.model_management
import nodes as comfy_nodes
from server import PromptServer

from .planning import IMAGE_NODE, PROMPT_NODE, Planner, fingerprint, request_from_graph
from .provider import generate
from .worker import PrefetchWorker


def scan_folderbatch_images(folder, extension, sort_by, order_by, seed):
    # Resolve the registered node when a prompt arrives, after custom node loading.
    queue_node = comfy_nodes.NODE_CLASS_MAPPINGS.get("FolderBatch Image Queue")
    folderbatch = sys.modules.get(queue_node.__module__) if queue_node else None
    scan_images = getattr(folderbatch, "get_files", None)
    if scan_images is None:
        raise ValueError("Install or update ComfyUI-FolderBatch to use its Image Queue with Prompt Prefetch.")
    return scan_images(folder, extension, sort_by, order_by, seed)


server = PromptServer.instance
planner = Planner(scan_folderbatch_images)
worker = PrefetchWorker(server.prompt_queue.get_current_queue_volatile, generate)


def prepare_prompt(data):
    graph = data.get("prompt", {})
    if not any(node.get("class_type") == PROMPT_NODE for node in graph.values()):
        return data
    running, queued = server.prompt_queue.get_current_queue_volatile()
    live_paths = {r["image_path"] for item in running + queued if (r := request_from_graph(item[2]))}
    try:
        data["prompt"] = planner.prepare(graph, data.get("client_id", "api"), live_paths)
    except (ValueError, KeyError, TypeError, OSError):
        # on_prompt_handler exceptions are swallowed by ComfyUI. Make preparation
        # failures explicit in the opted-in node instead of running a wrong image.
        for node in graph.values():
            if node.get("class_type") == PROMPT_NODE:
                node["inputs"]["request_json"] = json.dumps({"error":
                    "Could not resolve the queued image or prompt. Connect FolderBatch.image_path directly, "
                    "set a readable image folder, and use supported text/seed selection nodes."})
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

    def get_prompt(self, request_json="", **kwargs):
        if not request_json:
            raise RuntimeError("Queue this workflow through ComfyUI's /prompt endpoint to enable prefetch.")
        request = json.loads(request_json)
        if "error" in request:
            raise RuntimeError(request["error"])
        result = worker.wait(request["token"], comfy.model_management.throw_exception_if_processing_interrupted)
        return (result["response"], result.get("thinking", ""), True, "ready")


class NBResolvedImageQueue:
    """Internal replacement after enqueueing; retains FolderBatch UI events."""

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

    def run(self, image_path, image_count, current_index, image_fingerprint=""):
        if image_fingerprint and fingerprint(image_path) != json.loads(image_fingerprint):
            raise RuntimeError("Queued image changed. Queue this job again.")
        return {"result": (image_path, Path(image_path).stem, image_count,
                           (current_index + 1) / image_count, current_index),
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


NODE_CLASS_MAPPINGS = {PROMPT_NODE: NBPromptPrefetch, IMAGE_NODE: NBResolvedImageQueue,
                       "NBPrefetchTestRender": NBPrefetchTestRender}
NODE_DISPLAY_NAME_MAPPINGS = {PROMPT_NODE: "Prefetched LLM Prompt", IMAGE_NODE: "Queued Image Snapshot (internal)",
                               "NBPrefetchTestRender": "Prefetch Test Render (no GPU)"}
