"""Bounded training-only review of raw byte windows."""

from bisect import bisect_left, insort
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
import math
from statistics import median


DEFAULT_CAPACITY = 256
DEFAULT_MIN_GAP = 16
MAX_REVIEWS = 3
LOSS_HISTORY = 512
MIN_HISTORY = 32


@dataclass(frozen=True)
class ReplayConfig:
    ratio: float = 0.0
    capacity: int = DEFAULT_CAPACITY
    min_gap: int = DEFAULT_MIN_GAP

    def __post_init__(self):
        if not 0 <= self.ratio <= 1:
            raise ValueError("spaced replay ratio must be in [0, 1]")
        if not 1 <= self.capacity <= 4096:
            raise ValueError("spaced replay capacity must be in 1..4096")
        if not 1 <= self.min_gap <= 1_000_000:
            raise ValueError("spaced replay minimum gap must be in 1..1000000")


@dataclass
class Window:
    last_seen_step: int
    review_count: int = 0


class SpacedReplay:
    def __init__(self, config, domains, context):
        self.config = config
        self.domains = {id(raw): domain for domain, raw in domains.items()}
        self.context = context
        self.ratio = Fraction(str(config.ratio))
        self.entries = {}
        self.histories = {domain: deque() for domain in domains}
        self.sorted_losses = {domain: [] for domain in domains}
        self.loss_centers = {}
        self.admissions = 0
        self.evictions = 0
        self.replay_steps = 0
        self.study_steps = 0
        self.review_counts = [0] * MAX_REVIEWS
        self.spacing_totals = [0] * MAX_REVIEWS
        # Preserve the corpus objects that the row identifiers refer to.
        self.corpus = domains

    def _key(self, row):
        raw, index = row
        start = index * self.context
        return self.domains[id(raw)], raw[start:start + self.context + 1]

    def select(self, step, batches):
        """Replace every microbatch together, preserving domain and valid target counts."""
        numerator, denominator = self.ratio.numerator, self.ratio.denominator
        if (step + 1) * numerator // denominator == step * numerator // denominator:
            return None
        groups = [[(domain, len(chunk)) for domain, chunk in map(self._key, rows)]
                  for rows in batches]
        needed = Counter(group for batch in groups for group in batch)
        eligible = defaultdict(list)
        for (domain, chunk), entry in self.entries.items():
            group = (domain, len(chunk))
            due = entry.last_seen_step + (self.config.min_gap << entry.review_count)
            if group in needed and due <= step:
                eligible[group].append((due, chunk))
        if any(len(eligible[group]) < count for group, count in needed.items()):
            return None
        choices = {group: iter(sorted(windows)) for group, windows in eligible.items()}
        replacement = []
        for batch in groups:
            rows = []
            for group in batch:
                _, chunk = next(choices[group])
                key = (group[0], chunk)
                entry = self.entries[key]
                count = entry.review_count
                self.review_counts[count] += 1
                self.spacing_totals[count] += step - entry.last_seen_step
                entry.last_seen_step = step
                entry.review_count += 1
                if entry.review_count == MAX_REVIEWS:
                    del self.entries[key]
                    self.evictions += 1
                rows.append((chunk, 0))
            replacement.append(rows)
        self.replay_steps += 1
        return replacement

    def observe(self, step, batches, window_losses):
        """Admit mid-band difficulty relative to the current training loss scale."""
        self.study_steps += 1
        observed = defaultdict(list)
        for rows, losses in zip(batches, window_losses, strict=True):
            for row, loss in zip(rows, losses, strict=True):
                if not math.isfinite(loss):
                    raise ValueError("nonfinite spaced replay window loss")
                domain, chunk = self._key(row)
                observed[domain].append((chunk, loss))

        for domain, samples in observed.items():
            center = median(loss for _, loss in samples)
            if len(samples) == 1:
                previous = self.loss_centers.get(domain, center)
                self.loss_centers[domain] = (center + previous) / 2
                center = previous
            else:
                self.loss_centers[domain] = center
            history, ordered = self.histories[domain], self.sorted_losses[domain]
            size = len(ordered)
            lower = ordered[(size - 1) * 50 // 100] if size >= MIN_HISTORY else math.inf
            upper = ordered[(size - 1) * 85 // 100] if size >= MIN_HISTORY else -math.inf
            for chunk, raw_loss in samples:
                key, loss = (domain, chunk), raw_loss - center
                if key in self.entries:
                    self.entries[key].last_seen_step = step
                elif lower <= loss <= upper and lower < upper:
                    self._admit(key, step)
                if len(history) == LOSS_HISTORY:
                    ordered.pop(bisect_left(ordered, history.popleft()))
                history.append(loss)
                insort(ordered, loss)

    def _admit(self, key, step):
        if len(self.entries) == self.config.capacity:
            # Retain windows already progressing through their review schedule.
            victim = next((k for k, entry in self.entries.items() if not entry.review_count), None)
            if victim is None:
                return
            del self.entries[victim]
            self.evictions += 1
        self.entries[key] = Window(step)
        self.admissions += 1

    def metrics(self):
        reviews = sum(self.review_counts)
        return dict(admissions=self.admissions, evictions=self.evictions, buffered_windows=len(self.entries),
                    streaming_steps=self.study_steps, replay_steps=self.replay_steps,
                    reviews=reviews, reviews_by_number=list(self.review_counts),
                    mean_spacing_steps=sum(self.spacing_totals) / reviews if reviews else None,
                    mean_spacing_by_review=[total / count if count else None
                                            for total, count in zip(self.spacing_totals, self.review_counts)])

    def state_dict(self):
        return dict(
            entries=[(domain, chunk.hex(), entry.last_seen_step, entry.review_count)
                     for (domain, chunk), entry in self.entries.items()],
            histories={domain: list(history) for domain, history in self.histories.items()},
            loss_centers=dict(self.loss_centers),
            admissions=self.admissions, evictions=self.evictions, replay_steps=self.replay_steps,
            study_steps=self.study_steps, review_counts=list(self.review_counts),
            spacing_totals=list(self.spacing_totals),
        )

    def load_state_dict(self, state, expected_steps):
        if (set(state["histories"]) != self.histories.keys()
                or len(state["entries"]) > self.config.capacity
                or any(len(values) > LOSS_HISTORY for values in state["histories"].values())
                or state["replay_steps"] + state["study_steps"] != expected_steps):
            raise ValueError("spaced replay state disagrees with the epoch cursor or buffer geometry")
        self.entries = {(domain, bytes.fromhex(chunk)): Window(step, count)
                        for domain, chunk, step, count in state["entries"]}
        self.histories = {domain: deque(values) for domain, values in state["histories"].items()}
        self.sorted_losses = {domain: sorted(values) for domain, values in state["histories"].items()}
        self.loss_centers = dict(state["loss_centers"])
        self.admissions = state["admissions"]
        self.evictions = state["evictions"]
        self.replay_steps = state["replay_steps"]
        self.study_steps = state["study_steps"]
        self.review_counts = list(state["review_counts"])
        self.spacing_totals = list(state["spacing_totals"])
