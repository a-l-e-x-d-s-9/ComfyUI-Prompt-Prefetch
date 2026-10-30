"""A single CPU/network thread, independent of ComfyUI's prompt executor."""

from collections import Counter, deque
from dataclasses import dataclass, field
import logging
import threading
import time

from .planning import request_from_graph
from .provider import ProviderError


@dataclass
class Result:
    ready: threading.Event = field(default_factory=threading.Event)
    value: dict = field(default_factory=dict)
    error: str = ""
    consumed: bool = False


class PrefetchWorker:
    def __init__(self, queue_snapshot, generate):
        self.queue_snapshot = queue_snapshot
        self.generate = generate
        self.lock = threading.RLock()
        self.results = {}
        self.events = deque(maxlen=200)
        self.counts = Counter()
        self.in_flight = None
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, name="prompt-prefetch", daemon=True)

    def start(self):
        self.thread.start()

    def record(self, kind, token):
        with self.lock:
            self.counts[kind] += 1
            self.events.append({"event": kind, "token": token, "time": time.time()})
        if kind in ("started", "ready", "failed", "cancelled"):
            logging.info("[Prompt Prefetch] %s %s", kind, token[:8])

    def requests(self):
        running, queued = self.queue_snapshot()
        queued = sorted(queued, key=lambda item: item[0])
        current = request_from_graph(running[0][2], running[0][4]) if running else None
        following = request_from_graph(queued[0][2], queued[0][4]) if queued else None
        live = {r["token"] for item in running + queued if (r := request_from_graph(item[2], item[4]))}
        return current, following, live

    def run_once(self):
        current, following, live = self.requests()
        with self.lock:
            self.results = {key: value for key, value in self.results.items()
                            if key in live or not value.ready.is_set()}
            if not current:
                return
            result = self.results.get(current["token"])
            if result is None:
                candidate = current
            elif result.ready.is_set() and not result.error and result.consumed and following:
                candidate = following
            else:
                return
            token = candidate["token"]
            if token in self.results:
                return
            result = Result()
            self.results[token] = result
            self.in_flight = token
        self.record("started", token)

        def cancelled():
            return self.stopped.is_set() or token not in self.requests()[2]

        try:
            result.value = self.generate(candidate, cancelled, lambda kind: self.record(kind, token))
        except ProviderError as exc:
            result.error = str(exc)
        except Exception:
            # Never leak request URLs, keys, response bodies or image paths through
            # a provider/library exception into websocket history or exported PNGs.
            result.error = "Prompt preparation failed. Check the server profile and image accessibility."
        with self.lock:
            self.in_flight = None
            result.ready.set()
        self.record("cancelled" if cancelled() else "failed" if result.error else "ready", token)

    def run(self):
        while not self.stopped.is_set():
            try:
                self.run_once()
            except Exception:
                self.record("scheduler_error", "")
            self.stopped.wait(0.1)

    def wait(self, token, check_interrupt, timeout=600):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            check_interrupt()
            with self.lock:
                result = self.results.get(token)
                if result is not None and result.ready.is_set():
                    if result.error:
                        raise RuntimeError(result.error)
                    result.consumed = True
                    self.record("consumed", token)
                    return result.value
            if self.stopped.wait(0.05):
                raise RuntimeError("Prompt worker stopped.")
        raise RuntimeError("Timed out waiting for the prompt worker. Check /prompt_prefetch/status.")

    def status(self):
        with self.lock:
            return {"counts": dict(self.counts), "in_flight": self.in_flight,
                    "stored_results": len(self.results), "events": list(self.events)}
