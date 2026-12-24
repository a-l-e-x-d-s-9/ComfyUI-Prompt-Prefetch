# ComfyUI Prompt Prefetch

**Manager package** `comfyui-prompt-prefetch` · [License (MIT)](LICENSE)

Configure the provider locally. The bundled queue examples use [AlexDS9 FolderBatch](https://github.com/a-l-e-x-d-s-9/ComfyUI-FolderBatch). Remote providers receive selected images and may charge per request.

Generate a vision LLM prompt for the next queued image while the current video
renders. A background CPU/network thread makes the API request independently of
ComfyUI's single workflow execution queue. No second ComfyUI instance or worker
process is needed.

The worker prepares the current job on first use, then at most **one pending job
ahead**. Queueing an entire folder does not generate prompts for the entire
folder. Preparation advances only after the running job consumes its prompt.
Clearing the queue stops additional requests; a request already sent may still
finish and incur a charge. Reordering jobs can make a prepared prompt unused.

## Installation

On the machine running ComfyUI:

```sh
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/a-l-e-x-d-s-9/ComfyUI-Prompt-Prefetch.git
cd ComfyUI-Prompt-Prefetch
```

The runtime uses Pillow and aiohttp, already included with ComfyUI, plus the
Python standard library. Tested with Python 3.10. If Pillow is missing, install
`requirements.txt` using ComfyUI's Python environment.

Copy `config.example.json` to `config.local.json` on the server, set its endpoint,
and restrict its permissions:

```sh
cp config.example.json config.local.json
chmod 600 config.local.json
```

Configure the private profile below, then restart ComfyUI to load the nodes.

Set `profiles.default.base_url` to the OpenAI-compatible API base URL, normally
ending in `/v1`. Provide its key through `PREFETCH_LLM_API_KEY` in ComfyUI's
environment, or an `api_key` field in this private configuration file. A local
endpoint that needs no key may omit both. The node stores only a profile name.

`COMFY_PREFETCH_CONFIG` can point to a private configuration outside this package.
Keep that file separate when deploying the same source to another server. This
version supports OpenAI-compatible vision chat-completions endpoints. HTTP 429,
5xx and connection failures are retried up to the node's `max_retries` setting;
each attempt can incur provider charges. Cancellation prevents further retries.

To update the installed code, stop or wait for active jobs, run `git pull
--ff-only` in this directory, and restart ComfyUI. The ignored local configuration
and runtime files stay on the server. On another server, clone the repository
and configure its endpoint separately; credentials are never part of Git.

## MiniMax workflow

Load
[`examples/Automatic_MiniMax_H3_custom_prompt_not_blocking.json`](examples/Automatic_MiniMax_H3_custom_prompt_not_blocking.json).
Set the **AlexDS9 FolderBatch Image Queue** image folder and desired `start_at`. Configure
the **Prefetched LLM Prompt** node inside the prompt subgraph with a server profile
and model. The supplied workflow preserves the original scenario switches,
system prompt, common style prefix, sampling and caption-saving paths. Its LLM
node is replaced; video generation is enabled in this workflow.

The example's image folder and cached previews have been cleared for sharing.
Its existing video models and other custom nodes still need to be installed, as
with the source workflow. It additionally requires this package and [AlexDS9 FolderBatch](https://github.com/a-l-e-x-d-s-9/ComfyUI-FolderBatch).

FolderBatch's `queue_all` submits each job with the image selection made by
FolderBatch. Each API job stores the exact image path, fingerprint, selected
scenario, settings and a fresh request token. Both the renderer and background
worker use that selection. Changing an already selected image invalidates its
prompt request.

The worker only examines the actual first pending job. It does not predict jobs
that have not been queued or jump over an unrelated workflow. At least one future
video job must be pending to obtain overlap. The first job waits for its prompt;
later jobs wait only if their request has not finished.

For another workflow, provide an image path directly or connect an image source
that resolves its path when queued, such as **AlexDS9 FolderBatch Image Queue** with
static folder and sorting inputs. Send `response` to the video prompt input.
The connection can pass through a ComfyUI subgraph input. Frontend Set/Get nodes
are supported when they serialize to the original connection. Prompt settings can
come from constants, WAS Seed/Random Number nodes, Primitive value nodes,
Comfyroll 4-way text switches and simple text/display nodes.

A custom image source can expose a class method
`PREPARE_QUEUED_OUTPUTS(node, *, client_id, node_id)`. It returns output values in
socket order or `None` when the values require execution. The producer owns the
selected values and can store them on its submitted node so normal execution
uses the same values. Submission handlers run in registration order. A producer
should reuse the selection it already prepared for a submission.

## Testing without video generation

Use **Prefetch Test Render (no GPU)** as the output, connect `response` to `prompt`,
and set `seconds` to a few seconds. This simulates a busy workflow execution while
the next API request runs; it never loads H3 or another GPU model.

[`examples/Prompt_Prefetch_Test_no_video.json`](examples/Prompt_Prefetch_Test_no_video.json)
contains the original randomized prompt-selection subgraph and FolderBatch's
browser queue controls, with video generation replaced by a five-second simulated
render. Set its image folder to a small test folder. Its LLM profile is `mock`, so
it uses no API quota. Change the profile and model only when you want real calls.
The canvas explicitly labels mock mode; the generated prompt display sits below
the image controls. A server-specific real API test must use its configured
profile and actual model instead of `mock` / `test-model`.

The automated integration check refuses to run unless the test server is idle:

```sh
python tools/integration_check.py --url http://127.0.0.1:8188
```

This requires the example `mock` profile. It queues five jobs, checks that only
two requests start during the first simulated render, removes the other three
test jobs, then verifies both the overlap and correct image/prompt association.
It never clears unrelated jobs.

For two small real endpoint calls using generated color images:

```sh
python tools/integration_check.py --real --profile default --model YOUR_MODEL
```

Tests use the node's result path directly; no caption sidecars are required.
Results are held in memory for running and pending jobs and discarded after they
leave the queue. Each newly submitted job gets a fresh token, so repeated images
and changed settings cannot reuse a previous job's prompt accidentally. Queued
jobs and normal ComfyUI output metadata may contain local image paths and prompts,
but never the private endpoint profile contents.

`GET /prompt_prefetch/status` reports request counts, tokens and timestamps for
the last 200 events. It contains no image paths, prompts, endpoint URLs or keys.
Request errors deliberately omit endpoint response bodies and private addresses.

Run unit checks with:

```sh
python -m unittest discover -s tests -v
```

## Sharing

The public files contain no endpoint credentials, local machine addresses or
user-specific image directories. `config.local.json`, `.runtime/` and `private/`
are ignored. Distribute only source, tests, tools and sanitized examples; do not
publish your runtime config, output metadata or local workflow copies without
checking them. This project is MIT licensed; existing model/node dependencies
retain their own licenses.
