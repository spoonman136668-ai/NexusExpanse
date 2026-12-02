"""Index the raw solution spans scored by next-byte training."""

from bisect import bisect_right
from dataclasses import dataclass
import re


DEFAULT_RECORD_SEPARATOR = "\n\n"


def markers(delimiter, separator):
    if delimiter is None:
        return None
    if type(delimiter) is not str or type(separator) is not str:
        raise ValueError("loss delimiter and record separator must be strings")
    left, right = delimiter.encode("utf-8"), separator.encode("utf-8")
    if not 1 <= len(left) <= 256 or not 1 <= len(right) <= 256 or left == right:
        raise ValueError("use distinct nonempty loss delimiters and record separators up to 256 bytes")
    return left, right


@dataclass(frozen=True)
class SolutionSpans:
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    @classmethod
    def parse(cls, raw, delimiter, separator):
        # A delimiter that starts with a separator takes precedence at that offset.
        pattern = re.compile(re.escape(delimiter) + b"|" + re.escape(separator))
        starts, ends = [], []
        start = None
        for match in pattern.finditer(raw):
            if match[0] == delimiter:
                if start is None:
                    start = match.end()
            elif start is not None:
                starts.append(start)
                ends.append(match.end())
                start = None
        if start is not None and start < len(raw):
            starts.append(start)
            ends.append(len(raw))
        return cls(tuple(starts), tuple(ends))

    def within(self, start, end):
        index = bisect_right(self.ends, start)
        while index < len(self.starts) and self.starts[index] < end:
            yield max(start, self.starts[index]) - start, min(end, self.ends[index]) - start
            index += 1


def index_corpora(corpora, config):
    if config is None:
        return None
    return {raw: SolutionSpans.parse(raw, *config) for raw in corpora.values()}


def selected_bytes(rows, context, index):
    total = 0
    for raw, block in rows:
        start = block * context + 1
        end = min(start + context, len(raw))
        solution = sum(stop - begin for begin, stop in index[raw].within(start, end))
        total += solution or end - start
    return total
