"""Load one frozen Qwen on Metal and monitor its unified-memory budget."""

import fcntl
import gc
import json
import os
import random
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

LIMIT = 14_500_000_000


def config(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["out"] = Path("artifacts") / cfg["name"]
    cfg["out"].mkdir(parents=True, exist_ok=True)
    return cfg


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)


def cleanup() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


class MemoryGuard:
    """Reserve RSS headroom at the allocator and sample RSS + live Metal bytes."""

    def __init__(
        self, path: Path, limit: int = LIMIT, *, allocator_reserve: int = 1_700_000_000
    ):
        self.allocator_reserve = allocator_reserve
        self.limit = limit
        self.path = path
        self.process = psutil.Process()
        self.peak = 0
        self.start = time.monotonic()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def sample(self) -> int:
        allocated = torch.mps.current_allocated_memory()
        rss = self.process.memory_info().rss
        total = allocated + rss
        if total >= self.peak:
            self.peak = total
            self.rss_at_peak = rss
            self.mps_at_peak = allocated
        if total > self.limit:
            self.save("budget exceeded")
            os._exit(75)
        return total

    def watch(self) -> None:
        next_snapshot = self.start + 5
        while not self.done.wait(0.05):
            self.sample()
            if self.allocator_reserve == 0 and time.monotonic() >= next_snapshot:
                self.save("running")
                next_snapshot = time.monotonic() + 5

    def save(self, status: str) -> None:
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                dict(
                    peak_bytes=self.peak,
                    rss_at_peak=self.rss_at_peak,
                    mps_at_peak=self.mps_at_peak,
                    seconds=time.monotonic() - self.start,
                    status=status,
                    sample_ms=50,
                ),
                indent=2,
            )
        )

        temporary.replace(self.path)

    def __enter__(self):
        if not torch.backends.mps.is_available():
            raise RuntimeError("The experiment requires the native Metal device.")
        guard_path = (
            Path(tempfile.gettempdir()) / f"neural-mri-metal-{os.getuid()}.lock"
        )
        self.lease = guard_path.open("a+")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.lease.close()
            raise RuntimeError(
                "Another Neural MRI phase is using the Metal backbone."
            ) from exc
        try:
            return self._start_monitor()
        except BaseException:
            self.lease.close()
            raise

    def _start_monitor(self):
        free_budget = (
            self.limit - self.process.memory_info().rss - self.allocator_reserve
        )
        torch.mps.set_per_process_memory_fraction(
            free_budget / torch.mps.recommended_max_memory()
        )
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, typ, value, traceback):
        self.done.set()
        self.thread.join()
        try:
            self.sample()
            self.save("complete" if typ is None else str(value))
        finally:
            self.lease.close()


def spans(n: int) -> tuple[list[int], list[int]]:
    """Return inclusive regularization and intervention block indices."""
    end = min(n - 1, round(0.76 * n))
    return list(range(round(0.35 * n), end + 1)), list(range(round(0.60 * n), end + 1))


def format_chat(tokenizer, prompt: str | list[dict]) -> str:
    messages = (
        [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    )
    kwargs = dict(add_generation_prompt=True, tokenize=False)
    try:
        rendered = tokenizer.apply_chat_template(
            messages, enable_thinking=False, **kwargs
        )
    except TypeError as exc:
        if "enable_thinking" not in str(exc):
            raise
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    if rendered.rstrip().endswith("<think>"):
        rendered = rendered.rstrip() + "\n\n</think>\n\n"
    return rendered


class Backbone:
    """Own the single frozen base and its canonical prompt encoding."""

    def __init__(self, cfg: dict):
        try:
            source = snapshot_download(cfg["model"], local_files_only=True)
        except FileNotFoundError:
            source = cfg["model"]
        self.tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        if cfg.get("stream_weights"):
            from neural_mri.models.frozen_loader import load_frozen

            self.model = load_frozen(source)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                source,
                dtype=torch.bfloat16,
                device_map={"": "mps"},
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            )
        self.model.requires_grad_(False).eval()
        self.base_parameters = sum(p.numel() for p in self.model.parameters())
        self.base_tensor_bytes = sum(
            p.numel() * p.element_size() for p in self.model.parameters()
        )
        self.layers = self.model.model.layers
        self.width = self.model.config.hidden_size
        self.n = self.model.config.num_hidden_layers
        self.reg, self.band = spans(self.n)
        self.source = str(source)

    def batch(
        self, texts: list, suffixes: list[str] | None = None
    ) -> tuple[dict, torch.Tensor]:
        """Left pad after concatenation so the reply-start index is exact for every row."""
        ids = [
            self.tokenizer.encode(
                format_chat(self.tokenizer, t), add_special_tokens=False
            )
            for t in texts
        ]
        lengths = [len(x) for x in ids]
        if suffixes:
            ids = [
                x + self.tokenizer.encode(y, add_special_tokens=False)
                for x, y in zip(ids, suffixes, strict=True)
            ]
        if max(map(len, ids)) > 2048:
            raise ValueError(
                "Context exceeds 2048 tokens. Start a new session or shorten the prompt."
            )
        data = self.tokenizer.pad(
            {"input_ids": ids},
            padding=True,
            return_tensors="pt",
            pad_to_multiple_of=getattr(self, "batch_alignment", None)
            if len(ids) > 1
            else None,
        ).to("mps")
        indices = [
            data.input_ids.shape[1] - len(x) + n - 1 for x, n in zip(ids, lengths)
        ]
        return dict(data), torch.tensor(indices, device="mps")
