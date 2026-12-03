"""Immutable, resumable CPU training receipts for the Gate 12–14 DEV suite."""
import os
import platform
import json
import time
from contextlib import contextmanager

import torch

from benchmarks.dev_artifacts import atomic, digest, save_pt


def prepare_directory(path, root):
    path = path.resolve()
    if path.is_relative_to(root):
        raise ValueError("checkpoint directory must be outside the source tree")
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def writer(directory, name):
    with (directory / f"{name}.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def peak_rss():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("page_fault_count", wintypes.DWORD),
                ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                ("peak_paged_pool", ctypes.c_size_t), ("paged_pool", ctypes.c_size_t),
                ("peak_nonpaged_pool", ctypes.c_size_t), ("nonpaged_pool", ctypes.c_size_t),
                ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        get_memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not get_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.peak_working_set
    if platform.system() == "Linux":
        # Unlike getrusage after fork, this excludes the parent's prior RSS.
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        raise RuntimeError("Linux peak RSS unavailable")
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if platform.system() == "Darwin" else value * 1024


class EpochRun:
    def __init__(self, directory, name, identity, epochs, steps_per_epoch, *, device="cpu"):
        self.directory = directory
        self.name = name
        self.identity = identity
        self.epochs = epochs
        self.steps_per_epoch = steps_per_epoch
        self.device = torch.device(device)

    def paths(self, epoch):
        base = self.directory / f"{self.name}-epoch-{epoch:02}"
        return (base.with_suffix(".intent.json"), base.with_suffix(".pt"),
                base.with_suffix(".json"))

    @property
    def receipt(self):
        return self.directory / f"{self.name}.json"

    @property
    def checkpoint(self):
        return self.directory / f"{self.name}-final.pt"

    @property
    def keep_last_checkpoint(self):
        return self.identity.get("keep_last_checkpoint") is True

    def prune_path(self, epoch):
        return self.paths(epoch)[1].with_suffix(".pruned.json")

    def _read_epoch(self, epoch, parent, *, allow_missing=False):
        intent, checkpoint, meta = self.paths(epoch)
        if not (intent.exists() and meta.exists() and (allow_missing or checkpoint.exists())):
            raise RuntimeError(f"ambiguous epoch custody, replay refused: {checkpoint}")
        expected = dict(identity=self.identity, name=self.name, epoch=epoch, parent=parent)
        record = json.loads(meta.read_text())
        if (json.loads(intent.read_text()) != expected
                or any(record.get(k) != v for k, v in expected.items())
                or (checkpoint.exists() and record["sha256"] != digest(checkpoint))
                or len(record["losses"]) != self.steps_per_epoch):
            raise ValueError(f"epoch identity or hash mismatch: {checkpoint}")
        return record

    @staticmethod
    def _prune_record(old, new):
        return dict(epoch=old["epoch"], sha256=old["sha256"],
                    superseded_by_epoch=new["epoch"], superseded_by_sha256=new["sha256"])

    def history(self):
        parent = None
        history = []
        for epoch in range(1, self.epochs + 1):
            paths = self.paths(epoch)
            marker = self.prune_path(epoch) if self.keep_last_checkpoint else None
            if not any(p.exists() for p in paths) and not (marker and marker.exists()):
                continue
            if epoch != len(history) + 1:
                raise RuntimeError(f"ambiguous epoch custody, replay refused: {paths[1]}")
            record = self._read_epoch(epoch, parent, allow_missing=self.keep_last_checkpoint)
            parent = record["sha256"]
            history.append(record)
        if self.keep_last_checkpoint:
            for index, old in enumerate(history):
                epoch = old["epoch"]
                marker = self.prune_path(epoch)
                latest = index + 1 == len(history)
                if marker.exists():
                    if latest or json.loads(marker.read_text()) != self._prune_record(old, history[index + 1]):
                        raise ValueError(f"invalid checkpoint pruning receipt: {marker}")
                elif not self.paths(epoch)[1].exists():
                    raise RuntimeError(f"missing checkpoint without a pruning receipt: {self.paths(epoch)[1]}")
        return history

    def _prune(self, old, new):
        checkpoint = self.paths(old["epoch"])[1]
        if not checkpoint.exists():
            return
        marker = self.prune_path(old["epoch"])
        record = self._prune_record(old, new)
        if not marker.exists():
            atomic(marker, record)
        if json.loads(marker.read_text()) != record:
            raise ValueError(f"invalid checkpoint pruning receipt: {marker}")
        checkpoint.unlink()

    def read(self):
        history = self.history()
        record = json.loads(self.receipt.read_text())
        if (len(history) != self.epochs or record["identity"] != self.identity
                or record["name"] != self.name or not record["cold_equal"]
                or record["epochs"] != history or record["checkpoint"] != self.checkpoint.name
                or record["checkpoint_sha256"] != digest(self.checkpoint)
                or record["steps"] != self.epochs * self.steps_per_epoch):
            raise ValueError(f"invalid completed receipt: {self.receipt}")
        return record

    def advance(self, model, optimizer, epoch_limit, train_epoch, cold, evaluate, initial_hash,
                *, epoch_metrics=None, ema=None, training_state=None):
        with writer(self.directory, self.name):
            if self.receipt.exists():
                return self.read()
            start = time.monotonic()
            history = self.history()
            if self.keep_last_checkpoint:
                for old, new in zip(history, history[1:]):
                    # Retry deletion after a fully committed epoch was interrupted.
                    self._prune(old, new)
            completed = len(history)
            if history:
                restored = torch.load(self.paths(completed)[1], weights_only=True, map_location="cpu")
                model.load_state_dict(restored["model"])
                optimizer.load_state_dict(restored["optimizer"])
                steps = completed * self.steps_per_epoch
                if training_state is not None:
                    training_state.load_state_dict(restored["training_state"], steps)
                    steps = training_state.optimizer_steps
                if ema is not None:
                    ema.load_state_dict(restored["ema"], steps)
                torch.set_rng_state(restored["rng"])
                if self.device.type == "cuda":
                    torch.cuda.set_rng_state(restored["cuda_rng"], self.device)
                del restored
            for epoch in range(completed + 1, min(completed + epoch_limit, self.epochs) + 1):
                # A slice finishes at an epoch boundary. Leave a conservative
                # multiple of the slowest measured epoch for the next one.
                if epoch > completed + 1:
                    estimate = max(item["wall_seconds"] for item in history)
                    if time.monotonic() - start + 2 * estimate > 48:
                        break
                intent, checkpoint, meta = self.paths(epoch)
                data = dict(identity=self.identity, name=self.name, epoch=epoch,
                            parent=history[-1]["sha256"] if history else None)
                atomic(intent, data)
                wall, cpu = time.monotonic(), time.process_time()
                model.train()
                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.device)
                losses = train_epoch(epoch)
                if len(losses) != self.steps_per_epoch:
                    raise ValueError("wrong number of optimizer steps")
                state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             rng=torch.get_rng_state())
                if self.device.type == "cuda":
                    state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
                if ema is not None:
                    state["ema"] = ema.state_dict()
                if training_state is not None:
                    state["training_state"] = training_state.state_dict()
                save_pt(checkpoint, state)
                del state
                data.update(sha256=digest(checkpoint), losses=losses,
                            wall_seconds=time.monotonic() - wall,
                            cpu_seconds=time.process_time() - cpu, peak_rss_bytes=peak_rss())
                if epoch_metrics is not None:
                    data["telemetry"] = epoch_metrics(epoch, data["wall_seconds"])
                atomic(meta, data)
                if self.keep_last_checkpoint and history:
                    if self._read_epoch(epoch, data["parent"]) != data:
                        raise ValueError(f"committed epoch does not match its receipt: {checkpoint}")
                    self._prune(history[-1], data)
                history.append(data)
                print(f"{self.name} epoch {epoch}/{self.epochs} {data['wall_seconds']:.2f}s", flush=True)
            if len(history) != self.epochs:
                return None

            from nexus_expanse.jepa import state_hash
            model.eval()
            if ema is not None:
                ema.apply()
                ema.shadow.clear()
            final_hash = state_hash(model)
            if not self.checkpoint.exists():
                save_pt(self.checkpoint, model.state_dict())
            cold_hash, cold_seconds, cold_rss = cold(self.checkpoint)
            if cold_hash != final_hash:
                raise ValueError("fresh-process checkpoint digest mismatch")
            metrics = evaluate()
            if state_hash(model) != final_hash:
                raise ValueError("evaluation modified frozen weights")
            record = dict(
                identity=self.identity, name=self.name, initial_hash=initial_hash,
                epochs=history, steps=self.epochs * self.steps_per_epoch,
                training_seconds=sum(item["wall_seconds"] for item in history),
                training_cpu_seconds=sum(item["cpu_seconds"] for item in history),
                checkpoint=self.checkpoint.name, checkpoint_sha256=digest(self.checkpoint),
                final_hash=final_hash, cold_equal=True, cold_restore_seconds=cold_seconds,
                cold_peak_rss_bytes=cold_rss, evaluation_peak_rss_bytes=peak_rss(), **metrics,
            )
            atomic(self.receipt, record)
            return record


def update(model, optimizer, loss):
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite training loss")
    loss.backward()
    finish_update(model, optimizer)
    return float(loss.detach())


def finish_update(model, optimizer):
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
