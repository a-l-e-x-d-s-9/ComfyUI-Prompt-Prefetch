"""OpenAI-compatible vision requests; private profiles never enter workflows."""

import base64
import io
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from PIL import Image, ImageOps

from .planning import fingerprint


class ProviderError(RuntimeError):
    pass


def load_profile(name):
    filename = os.environ.get("COMFY_PREFETCH_CONFIG", str(Path(__file__).with_name("config.local.json")))
    try:
        profiles = json.loads(Path(filename).read_text(encoding="utf-8"))["profiles"]
    except (OSError, ValueError, KeyError):
        raise ProviderError("Configure config.local.json or COMFY_PREFETCH_CONFIG on the ComfyUI server.") from None
    if name not in profiles:
        raise ProviderError("Endpoint profile is not configured on this server.")
    return profiles[name]


def generate(request, cancelled, event):
    profile = load_profile(request["endpoint_profile"])
    path = request["image_path"]
    if fingerprint(path) != request["image_fingerprint"]:
        raise ProviderError("Image changed after queueing. Queue the job again.")
    if cancelled():
        raise ProviderError("Request cancelled before sending.")
    provider = profile.get("provider", "openai")
    if provider == "mock":
        event("api_attempt")
        deadline = time.monotonic() + float(profile.get("delay_seconds", 1))
        while time.monotonic() < deadline:
            if cancelled():
                raise ProviderError("Mock request cancelled.")
            time.sleep(0.05)
        return {"response": f"[Shot 1]\nTest prompt for {Path(path).name}.\n\nDialogue:\nNone.", "thinking": ""}
    if provider != "openai":
        raise ProviderError("This version supports OpenAI-compatible vision endpoints only.")
    url = profile.get("base_url", "").rstrip("/")
    if not url.startswith(("http://", "https://")) or urlsplit(url).username or urlsplit(url).password:
        raise ProviderError("Configure an HTTP(S) base_url without embedded credentials.")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((int(profile.get("image_max_side", 1024)),) * 2)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
    if fingerprint(path) != request["image_fingerprint"]:
        raise ProviderError("Image changed while preparing the request. Queue the job again.")
    image_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    messages = []
    if request.get("system_message"):
        messages.append({"role": "system", "content": request["system_message"]})
    messages.append({"role": "user", "content": [
        {"type": "text", "text": request.get("user_input", "")},
        {"type": "image_url", "image_url": {"url": image_url}}]})
    body = {"model": request["model"], "messages": messages, "stream": False,
            "temperature": request.get("temperature", 0.8), "seed": request.get("seed", 42)}
    if request.get("max_tokens", 0):
        body["max_tokens"] = request["max_tokens"]
    if request.get("top_p", 1) != 1:
        body["top_p"] = request["top_p"]
    if request.get("reasoning", "default") != "default":
        body["reasoning_effort"] = request["reasoning"]
    body.update(profile.get("extra_body", {}))
    key = profile.get("api_key") or os.environ.get(profile.get("api_key_env", ""), "")
    headers = {"Content-Type": "application/json", **profile.get("headers", {})}
    if key:
        headers["Authorization"] = "Bearer " + key
    attempts = int(request.get("max_retries", 2)) + 1
    for attempt in range(attempts):
        if cancelled():
            raise ProviderError("Request cancelled before sending.")
        event("api_attempt")
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=float(profile.get("timeout_seconds", 180))) as response:
                payload = json.load(response)
            message = payload["choices"][0]["message"]
            content = message.get("content", "")
            if isinstance(content, list):
                content = "".join(item.get("text", "") for item in content if isinstance(item, dict))
            if not isinstance(content, str) or not content.strip():
                raise ProviderError("Endpoint returned an empty prompt.")
            return {"response": content.strip(), "thinking": message.get("reasoning_content", "") or ""}
        except urllib.error.HTTPError as exc:
            retry = exc.code == 429 or exc.code >= 500
            error = f"LLM endpoint returned HTTP {exc.code}. Check the server profile or quota."
            exc.close()
        except (urllib.error.URLError, TimeoutError, OSError):
            retry, error = True, "LLM connection failed or timed out. Check the server profile."
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderError("Endpoint returned an invalid chat-completions response.") from None
        if not retry or attempt + 1 == attempts:
            raise ProviderError(error) from None
        deadline = time.monotonic() + min(2 ** attempt, 8)
        while time.monotonic() < deadline:
            if cancelled():
                raise ProviderError("Request cancelled before retrying.")
            time.sleep(0.1)
