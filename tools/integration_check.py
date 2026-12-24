#!/usr/bin/env python3
"""Run bounded, model-free checks against an idle ComfyUI server."""

import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8188")
    parser.add_argument("--profile", default="mock")
    parser.add_argument("--model", default="test-model")
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--real", action="store_true", help="Call the configured paid endpoint for two jobs.")
    args = parser.parse_args()

    def api(route, data=None):
        req = urllib.request.Request(args.url + route,
            data=None if data is None else json.dumps(data).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                content = response.read()
                return json.loads(content) if content else {}
        except urllib.error.HTTPError as error:
            print(error.read().decode())
            raise SystemExit("ComfyUI rejected the test prompt.") from None

    queue = api("/queue")
    if queue["queue_running"] or queue["queue_pending"]:
        raise SystemExit("Run on an idle test server; existing jobs were left untouched.")
    folder = Path(__file__).resolve().parents[1] / ".runtime" / "integration_images"
    folder.mkdir(parents=True, exist_ok=True)
    for i, color in enumerate(["red", "green", "blue", "yellow", "orange"]):
        Image.new("RGB", (64, 64), color).save(folder / f"image_{i:02}.png")
    baseline = api("/prompt_prefetch/status")["counts"].get("api_attempt", 0)
    prompt_ids, tokens = [], []
    count = 2 if args.real else args.jobs
    for index in range(count):
        prompt = {
            "q": {"class_type": "AlexDS9 FolderBatch Image Queue", "inputs": {
                "folder": str(folder), "extension": "*.png", "start_at": index,
                "auto_queue": False, "queue_all": False, "sort_by": "Name", "order_by": "A-Z",
                "seed": 1, "image_limit": 0}},
            "p": {"class_type": "NBPromptPrefetch", "inputs": {
                "image_path": ["q", 0], "endpoint_profile": args.profile, "model": args.model,
                "system_message": "Describe an image in one brief sentence.",
                "user_input": "Name the dominant color. Reply in one sentence only.",
                "temperature": 0.8, "reasoning": "default", "max_tokens": 64,
                "top_p": 1.0, "seed": 42 + index, "max_retries": 0}},
            "render": {"class_type": "NBPrefetchTestRender", "inputs": {"prompt": ["p", 0], "seconds": 5.0}}
        }
        prompt_ids.append(api("/prompt", {"prompt": prompt, "client_id": "prefetch-integration"})["prompt_id"])
    # Only two requests may start while the first job is consuming its render time.
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        status = api("/prompt_prefetch/status")
        consumed = [e for e in status["events"] if e["event"] == "consumed"]
        current = api("/queue")["queue_running"]
        if current and current[0][1] == prompt_ids[0] and len(consumed) and status["counts"].get("api_attempt", 0) >= baseline + 2:
            tokens = [e["token"] for e in status["events"] if e["event"] == "started"][-2:]
            time.sleep(0.4)
            assert api("/prompt_prefetch/status")["counts"]["api_attempt"] == baseline + 2
            break
        if api("/history/" + prompt_ids[0]):
            # A real endpoint may take longer than the simulated render. The
            # timestamp assertion below still checks whether the request started.
            break
        time.sleep(0.1)
    else:
        raise AssertionError("First test job did not progress.")

    if not args.real:
        api("/queue", {"delete": prompt_ids[2:]})
    expected = prompt_ids if args.real else prompt_ids[:2]
    histories = {}
    while time.monotonic() < deadline:
        for prompt_id in expected:
            histories.update(api("/history/" + prompt_id))
        if all(prompt_id in histories for prompt_id in expected):
            break
        time.sleep(0.2)
    assert all(prompt_id in histories for prompt_id in expected), "Jobs did not finish in time."
    for prompt_id in expected:
        assert histories[prompt_id]["status"]["status_str"] == "success", histories[prompt_id]["status"]
    first = histories[expected[0]]["outputs"]["render"]
    second = histories[expected[1]]["outputs"]["render"]
    requests = [json.loads(histories[pid]["prompt"][2]["p"]["inputs"]["request_json"]) for pid in expected]
    status = api("/prompt_prefetch/status")
    started = next(e["time"] for e in status["events"]
                   if e["event"] == "api_attempt" and e["token"] == requests[1]["token"])
    ready = next(e["time"] for e in status["events"]
                 if e["event"] == "ready" and e["token"] == requests[1]["token"])
    assert started < first["render_finished"][0] and ready > first["render_started"][0], "Next prompt did not overlap rendering."
    assert requests[0]["image_path"] != requests[1]["image_path"]
    assert "image_00.png" in first["text"][0] if not args.real else True
    assert "image_01.png" in second["text"][0] if not args.real else True
    actual = status["counts"].get("api_attempt", 0) - baseline
    assert actual == 2, f"Expected two requests, got {actual}."
    print(json.dumps({"passed": True, "provider": args.profile, "jobs_queued": count,
                      "jobs_completed": len(expected), "api_attempts": actual,
                      "next_request_overlapped_render": True,
                      "first_render_seconds": round(first["render_finished"][0] - first["render_started"][0], 3),
                      "second_prompt": second["text"][0] if args.real else "correct image association"}, indent=2))


if __name__ == "__main__":
    main()
