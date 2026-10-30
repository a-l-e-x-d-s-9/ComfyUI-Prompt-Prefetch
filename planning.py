"""Resolve only file selection and the small, CPU-only prompt selection graph."""

import copy
import glob
import json
import os
from pathlib import Path
import random
import re
import uuid

PROMPT_NODE = "NBPromptPrefetch"
IMAGE_NODE = "NBResolvedImageQueue"


def image_files(settings):
    folder = settings["folder"]
    if not folder.strip():
        raise ValueError("Set the FolderBatch image folder before queueing.")
    patterns = re.split(r"[;,\n]+", settings.get("extension", "*.png;*.jpg;*.jpeg;*.webp;*.bmp"))
    files = sorted({os.path.abspath(p) for pattern in patterns if pattern.strip()
                    for p in glob.glob(os.path.join(folder, pattern.strip())) if os.path.isfile(p)})
    order = settings.get("sort_by", "Name")
    if order == "Name":
        files.sort(key=os.path.basename)
    elif order == "Date":
        files.sort(key=os.path.getmtime)
    elif order == "Random":
        random.Random(settings.get("seed", 0)).shuffle(files)
    if settings.get("order_by", "A-Z") == "Z-A":
        files.reverse()
    limit = max(0, int(settings.get("image_limit", 0)))
    return files[:limit] if limit else files


def fingerprint(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


class SelectionGraph:
    """No arbitrary node execution, GPU access, global RNG changes or API calls."""

    def __init__(self, graph):
        self.graph = graph
        self.cache = {}
        self.visiting = set()

    def value(self, value):
        if not (isinstance(value, list) and len(value) == 2 and str(value[0]) in self.graph):
            return value
        node_id, slot = str(value[0]), value[1]
        if node_id not in self.cache:
            if node_id in self.visiting:
                raise ValueError("Cycle in prompt selection graph.")
            self.visiting.add(node_id)
            node = self.graph[node_id]
            kind, raw = node["class_type"], node["inputs"]
            if kind == "CR Text Input Switch (4 way)":
                choice = int(self.value(raw["Input"]))
                choice = choice if choice in (1, 2, 3) else 4
                result = (self.value(raw.get(f"text{choice}", "")), "")
            elif kind in ("PrimitiveStringMultiline", "PrimitiveString"):
                result = (self.value(raw["value"]),)
            elif kind in ("PrimitiveInt", "PrimitiveFloat", "PrimitiveBoolean"):
                result = (self.value(raw["value"]),)
            elif kind in ("Text Multiline", "String to Text", "ShowText|pysssss"):
                result = (self.value(raw.get("text", raw.get("string", ""))),)
            elif kind == "Seed":
                seed = int(self.value(raw["seed"]))
                result = ({"seed": seed}, seed, float(seed), seed)
            elif kind in ("Seed (rgthree)", "RandomNoise"):
                seed = int(self.value(raw.get("seed", raw.get("noise_seed", 0))))
                if seed < 0:
                    raise ValueError("Use a fixed or frontend-randomized seed for prefetch.")
                result = (seed,)
            elif kind == "Random Number":
                rng = random.Random(self.value(raw["seed"]))
                minimum, maximum = self.value(raw["minimum"]), self.value(raw["maximum"])
                mode = raw["number_type"]
                number = (rng.randint(int(minimum), int(maximum)) if mode == "integer" else
                          rng.uniform(minimum, maximum) if mode == "float" else rng.random())
                result = (number, float(number), round(number))
            elif kind == IMAGE_NODE:
                p = raw["image_path"]
                count, index = raw["image_count"], raw["current_index"]
                result = (p, Path(p).stem, count, (index + 1) / count, index)
            else:
                raise ValueError(f"Unsupported prompt-selection node: {kind}. Use constants or supported text/seed nodes.")
            self.cache[node_id] = result
            self.visiting.remove(node_id)
        return self.cache[node_id][slot]


class Planner:
    def __init__(self):
        self.snapshots = {}

    def prepare(self, graph, batch_key, live_paths):
        graph = copy.deepcopy(graph)
        targets = [key for key, node in graph.items() if node.get("class_type") == PROMPT_NODE]
        if not targets:
            return graph
        if len(targets) != 1:
            raise ValueError("Use one Prefetched LLM Prompt node per queued workflow.")
        target = graph[targets[0]]
        # Requeued API prompts must get fresh tokens and new requests.
        target["inputs"].pop("request_json", None)
        path_link = target["inputs"]["image_path"]
        if isinstance(path_link, list):
            queue_id, slot = str(path_link[0]), path_link[1]
            source = graph[queue_id]
            if slot != 0 or source["class_type"] not in ("FolderBatch Image Queue", IMAGE_NODE):
                raise ValueError("Connect FolderBatch Image Queue.image_path directly to the prefetch node.")
            if source["class_type"] == "FolderBatch Image Queue":
                settings = source["inputs"]
                signature = json.dumps([batch_key, {k: settings.get(k) for k in
                    ("folder", "extension", "sort_by", "order_by", "seed", "image_limit")}], sort_keys=True)
                snapshot = self.snapshots.get(signature)
                if snapshot is None or not set(snapshot).intersection(live_paths):
                    snapshot = image_files(settings)
                    self.snapshots[signature] = snapshot
                if not snapshot:
                    raise ValueError("No images match the selected folder and extensions.")
                index = max(0, min(int(settings.get("start_at", 0)), len(snapshot) - 1))
                graph[queue_id] = {"class_type": IMAGE_NODE, "inputs": {
                    "image_path": snapshot[index], "image_count": len(snapshot), "current_index": index,
                    "image_fingerprint": json.dumps(fingerprint(snapshot[index]))}}
        resolver = SelectionGraph(graph)
        inputs = target["inputs"]
        request = {key: resolver.value(value) for key, value in inputs.items()}
        path = os.path.abspath(request["image_path"])
        request.update(token=uuid.uuid4().hex, image_path=path, image_fingerprint=fingerprint(path))
        # Freeze CPU selection as well as the image. The remaining scenario graph can
        # still drive its existing previews, but cannot alter the paid request.
        for key, value in request.items():
            if key in inputs and key != "image_path":
                inputs[key] = value
        inputs["request_json"] = json.dumps(request)
        active = set(live_paths) | {path}
        self.snapshots = {k: v for k, v in self.snapshots.items() if set(v).intersection(active)}
        return graph


def request_from_graph(graph, outputs=None):
    reachable = set(graph) if outputs is None else set()
    pending = list(outputs or [])
    while pending:
        key = str(pending.pop())
        if key in reachable or key not in graph:
            continue
        reachable.add(key)
        for value in graph[key].get("inputs", {}).values():
            if isinstance(value, list) and len(value) == 2 and str(value[0]) in graph:
                pending.append(str(value[0]))
    for key in reachable:
        node = graph[key]
        if node.get("class_type") == PROMPT_NODE:
            raw = node.get("inputs", {}).get("request_json", "")
            if raw:
                request = json.loads(raw)
                if "error" not in request:
                    return request
    return None
