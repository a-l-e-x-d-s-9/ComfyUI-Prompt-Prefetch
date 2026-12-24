#!/usr/bin/env python3
"""Adapt the supplied MiniMax workflow without copying private runtime data."""

import argparse
import copy
import json
from pathlib import Path
import uuid


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if k not in
                ("videopreview", "mnemic_llm_models", "custom_endpoint", "widgets_values_named")}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, str) and ("/home/" in value or "/care/" in value or "/workspace/" in value):
        return ""
    return value


def adapt(workflow):
    workflow = copy.deepcopy(workflow)
    definitions = workflow.get("definitions", {}).get("subgraphs", [])
    subgraph = next(g for g in definitions if any(n["type"] == "MNeMiC_LLMAPI" for n in g["nodes"]))
    llm = next(n for n in subgraph["nodes"] if n["type"] == "MNeMiC_LLMAPI")
    settings = llm["widgets_values_named"]
    root = next(n for n in workflow["nodes"] if n["type"] == subgraph["id"])
    queue = next(n for n in workflow["nodes"] if n["type"] in ("FolderBatch Image Queue", "AlexDS9 FolderBatch Image Queue"))
    path_slot = len(subgraph["inputs"])
    internal_id = max(link["id"] for link in subgraph["links"]) + 1
    external_id = max(link[0] for link in workflow["links"]) + 1
    source = subgraph["inputNode"]["id"]
    subgraph["inputs"].append({"id": str(uuid.uuid4()), "name": "image_path", "type": "STRING",
                               "linkIds": [internal_id], "pos": [0, 0]})
    root["inputs"].append({"name": "image_path", "type": "STRING", "link": external_id})
    queue["outputs"][0]["links"].append(external_id)
    workflow["links"].append([external_id, queue["id"], 0, root["id"], path_slot, "STRING"])
    workflow["last_link_id"] = external_id
    old_image_links = {i.get("link") for i in llm["inputs"] if i["name"] in ("images", "video")}
    subgraph["links"] = [link for link in subgraph["links"] if link["id"] not in old_image_links]
    for node in subgraph["nodes"]:
        for output in node.get("outputs", []):
            if output.get("links"):
                output["links"] = [link for link in output["links"] if link not in old_image_links]
    old_input_names = [item["name"] for item in llm["inputs"]]
    new_input_slots = {"user_input": 1, "seed": 2}
    for link in subgraph["links"]:
        if link["target_id"] == llm["id"]:
            link["target_slot"] = new_input_slots[old_input_names[link["target_slot"]]]
    subgraph["links"].append({"id": internal_id, "origin_id": source, "origin_slot": path_slot,
                               "target_id": llm["id"], "target_slot": 0, "type": "STRING"})
    llm["inputs"] = [{"name": "image_path", "type": "STRING", "link": internal_id}] + [
        {**item} for name in ("user_input", "seed") for item in llm["inputs"] if item["name"] == name]
    llm["type"] = "NBPromptPrefetch"
    llm["title"] = "Prefetched LLM Prompt (one queued job ahead)"
    llm["properties"] = {"Node name for S&R": "NBPromptPrefetch"}
    llm["widgets_values"] = ["default", settings["model"], settings["system_message"],
                               settings["user_input"], settings["temperature"], settings["reasoning"],
                               settings["max_tokens"], settings["top_p"], settings["seed"],
                               "randomize", settings["max_retries"]]
    subgraph["name"] = "Video prompt with background prefetch"
    for graph in [workflow] + definitions:
        for node in graph["nodes"]:
            if node["type"] == "ShowText|pysssss":
                node["widgets_values"] = []
    queue["widgets_values"][0] = ""
    queue["widgets_values"][2] = 0
    workflow["id"] = str(uuid.uuid4())
    workflow["revision"] = 0
    return clean(workflow)


def test_workflow(workflow, profile="mock"):
    workflow = copy.deepcopy(workflow)
    keep = {160, 161, 162, 163, 170, 179, 193, 194, 229, 231, 286, 287, 325}
    workflow["nodes"] = [node for node in workflow["nodes"] if node["id"] in keep]
    workflow["links"] = [link for link in workflow["links"] if link[1] in keep and link[3] in keep]
    valid = {link[0] for link in workflow["links"]}
    for node in workflow["nodes"]:
        for item in node.get("inputs", []):
            if item.get("link") not in valid:
                item["link"] = None
        for item in node.get("outputs", []):
            if item.get("links"):
                item["links"] = [link for link in item["links"] if link in valid]
    render_id = max(keep) + 1
    link_id = max(valid) + 1
    workflow["nodes"].append({"id": render_id, "type": "NBPrefetchTestRender", "pos": [0, 0],
        "size": [330, 100], "flags": {}, "order": 99, "mode": 0,
        "inputs": [{"name": "prompt", "type": "STRING", "link": link_id}],
        "outputs": [], "properties": {"Node name for S&R": "NBPrefetchTestRender"},
        "widgets_values": [5.0], "title": "Simulated video render — no GPU model"})
    workflow["links"].append([link_id, 286, 0, render_id, 0, "STRING"])
    next(n for n in workflow["nodes"] if n["id"] == 286)["outputs"][0]["links"].append(link_id)
    llm = next(n for g in workflow["definitions"]["subgraphs"] for n in g["nodes"]
               if n["type"] == "NBPromptPrefetch")
    llm["widgets_values"][0] = profile
    if profile == "mock":
        llm["widgets_values"][1] = "test-model"
    label = "MOCK — no LLM API calls" if profile == "mock" else "REAL LLM — " + llm["widgets_values"][1]
    next(n for n in workflow["nodes"] if n["id"] == 229)["title"] = label
    display = next(n for n in workflow["nodes"] if n["id"] == 325)
    display["title"] = "Generated video prompt — response plus common instructions"
    display["size"] = [980, 500]
    note_id = render_id + 1
    workflow["nodes"].append({"id": note_id, "type": "MarkdownNote", "pos": [0, -250],
        "size": [980, 200], "flags": {}, "order": 0, "mode": 0,
        "inputs": [], "outputs": [], "properties": {}, "title": label,
        "widgets_values": [f"# {label}\n\n"
            + ("This workflow returns mock text. It does not contact an LLM.\n\n" if profile == "mock"
               else "This workflow calls the configured LLM endpoint using the input images.\n\n")
            + "The generated prompt appears in the large text display below the image controls after the response finishes. "
              "Video rendering is simulated; no video model is loaded."]})
    if profile != "mock":
        queue = next(n for n in workflow["nodes"] if n["id"] == 160)
        queue["widgets_values"][2] = 0
        queue["widgets_values"][8] = 2
    workflow["last_node_id"], workflow["last_link_id"] = note_id, link_id
    workflow["groups"] = []
    workflow["extra"]["ue_links"] = []
    workflow["extra"]["links_added_by_ue"] = []
    workflow["id"] = str(uuid.uuid4())
    for node in workflow["nodes"]:
        column, row = {
            160: (0, 0), 163: (1, 0), 161: (2, 0), 162: (1, 1), 170: (2, 1),
            179: (0, 2.75), 194: (1, 2.75), 193: (2, 2.75), 231: (3, 2.75), 229: (3, 0),
            287: (3, 1), 286: (4, 0), 325: (0, 1.3), render_id: (5, 0), note_id: (0, -0.625)
        }[node["id"]]
        node["pos"] = [column * 520, row * 400]
    workflow["extra"]["ds"] = {"scale": 0.5, "offset": [50, 300]}
    return workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--test-destination", type=Path)
    args = parser.parse_args()
    result = adapt(json.loads(args.source.read_text()))
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if args.test_destination:
        args.test_destination.write_text(json.dumps(test_workflow(result), indent=2, ensure_ascii=False) + "\n")
    print(f"Created {args.destination.name}; set its image folder and server endpoint profile before running.")


if __name__ == "__main__":
    main()
