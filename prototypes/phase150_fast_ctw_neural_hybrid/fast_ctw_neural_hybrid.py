"""Bounded byte-alphabet Bayesian context tree; CPU reference, no model hooks.

Predict before observe. Returned CTW tensor is borrowed until next predict;
clone only if retaining it. Single stream, not thread-safe.
"""
from array import array
import math
import sys
import torch

ALPHABET = 256
UNIFORM = 1.0 / ALPHABET
CAP = 16 * 1024 * 1024


class FastCTW:
    """Depth-D stop/split Bayesian mixture of 256-symbol KT estimators.

    Nodes use contiguous count/child/symbol arrays. Unallocated contexts have
    a uniform prior; at capacity they remain permanently uniform. Short
    histories have a virtual uniform split child. No eviction or count decay.
    """
    def __init__(self, depth=6, max_nodes=4096):
        if type(depth) is not int or not 0 <= depth <= 32:
            raise ValueError('depth must be in [0,32]')
        if type(max_nodes) is not int or not 1 <= max_nodes <= 4096:
            raise ValueError('max_nodes must be in [1,4096]')
        self.depth, self.max_nodes = depth, max_nodes
        n = max_nodes * ALPHABET
        self.count = array('Q', [0]) * n
        self.child = array('I', [0]) * n
        self.symbol = array('B', [0]) * n
        self.used = array('H', [0]) * max_nodes
        self.total = array('Q', [0]) * max_nodes
        # log posterior odds of stop vs split; avoids irreversible rounding.
        self.odds = array('d', [0.0]) * max_nodes
        self.history = bytearray(depth)
        self.length = 0
        self.nodes = 1
        self.path = array('I', [0]) * (depth + 1)
        self.weights = array('d', [0]) * (depth + 1)
        self.path_len = 0
        self.cached = False
        self.buf = array('d', [UNIFORM]) * ALPHABET
        self.output = torch.frombuffer(self.buf, dtype=torch.float64)
        if self.memory_bytes() > CAP:
            raise ValueError('memory cap exceeded')

    def memory_bytes(self):
        """Conservative owned-state estimate, includes buffers and 16 KiB
        metadata/temporary allowance; excludes external model and caller copies.
        Not a process RSS bound (PyTorch runtime is shared)."""
        return 16384 + sys.getsizeof(self) + sys.getsizeof(self.__dict__) + sum(
            sys.getsizeof(x) for x in (self.count, self.child, self.symbol,
                self.used, self.total, self.odds, self.history, self.path,
                self.weights, self.buf, self.output))

    @staticmethod
    def _stop(odds):
        if odds >= 0:
            z = math.exp(-odds)
            return 1.0 / (1.0 + z), z / (1.0 + z)
        z = math.exp(odds)
        return z / (1.0 + z), 1.0 / (1.0 + z)

    def _path(self, create=False):
        node = 0
        k = 1
        for i in range(self.length):
            slot = (node << 8) + self.history[i]
            nxt = self.child[slot]
            if not nxt:
                if not create or self.nodes == self.max_nodes:
                    break
                nxt = self.nodes
                self.nodes += 1
                self.child[slot] = nxt
            node = nxt
            self.path[k] = node
            k += 1
        self.path_len = k
        self.cached = True

    def predict(self):
        """Full simplex, FP64 borrowed CPU tensor. No per-node tensor ops."""
        if not self.cached:
            self._path()
        remaining = 1.0
        base = 0.0
        path, weights, total = self.path, self.weights, self.total
        for i in range(self.path_len):
            node = path[i]
            if i == self.depth:
                stop, split = 1.0, 0.0
            else:
                stop, split = self._stop(self.odds[node])
            w = remaining * stop / (total[node] + 128.0)
            weights[i] = w
            base += 0.5 * w
            remaining *= split
        base += remaining * UNIFORM
        self.output.fill_(base)
        buf, count, symbol, used = self.buf, self.count, self.symbol, self.used
        for i in range(self.path_len):
            node = path[i]
            off = node << 8
            w = weights[i]
            for j in range(off, off + used[node]):
                b = symbol[j]
                buf[b] += w * count[off + b]
        return self.output

    def observe(self, byte):
        """Update both KT and split evidence only after target is revealed."""
        if type(byte) is not int or not 0 <= byte < ALPHABET:
            raise ValueError('expected integer byte')
        if self.total[0] == (1 << 64) - 1:
            raise OverflowError('counter capacity exhausted')
        if not self.cached or self.path_len < self.length + 1:
            self._path(create=True)
        split_p = UNIFORM
        count, total, odds = self.count, self.total, self.odds
        for i in range(self.path_len - 1, -1, -1):
            node = self.path[i]
            off = node << 8
            slot = off + byte
            c = count[slot]
            kt = (c + 0.5) / (total[node] + 128.0)
            if i == self.depth:
                split_p = kt
            else:
                stop, split = self._stop(odds[node])
                mixed = stop * kt + split * split_p
                odds[node] += math.log(kt / split_p)
                split_p = mixed
            if not c:
                self.symbol[off + self.used[node]] = byte
                self.used[node] += 1
            count[slot] = c + 1
            total[node] += 1
        if self.depth:
            self.history[1:] = self.history[:-1]
            self.history[0] = byte
            self.length = min(self.depth, self.length + 1)
        self.cached = False


class FastCTWNeuralHybrid:
    """Frozen neural logits + online CTW. Output is log-probability when on,
    original logits object when off. Neural call is caller-owned (no donor).
    Hedge uses prior expert losses, not current target or hybrid losses.
    """
    donor_forward_calls = 0
    added_neural_parameters = 0
    added_kv_cache_bytes = 0

    def __init__(self, *, enabled=True, mode='arithmetic', eta=0.05,
                 depth=6, max_nodes=4096):
        if mode not in ('arithmetic', 'geometric'):
            raise ValueError('unknown mixing mode')
        if not math.isfinite(eta) or eta <= 0:
            raise ValueError('eta must be positive and finite')
        self.enabled, self.mode, self.eta = enabled, mode, eta
        self.ctw = FastCTW(depth, max_nodes) if enabled else None
        self.log_odds = 0.0
        self.pending = None

    @property
    def ctw_weight(self):
        return FastCTW._stop(self.log_odds)[0]

    @torch.no_grad()
    def predict(self, logits):
        if not self.enabled:
            return logits
        if self.pending is not None:
            raise RuntimeError('observe previous prediction first')
        if logits.shape != (ALPHABET,) or logits.device.type != 'cpu' or not logits.is_floating_point():
            raise ValueError('expected CPU floating [256] logits')
        neural = torch.log_softmax(logits.detach().double(), dim=0)
        if not torch.isfinite(neural).all():
            raise ValueError('nonfinite neural logits')
        ctw = self.ctw.predict().log()
        w = self.ctw_weight
        if self.mode == 'geometric':
            mix = torch.log_softmax((1-w)*neural + w*ctw, dim=0)
        else:
            # Stable log-domain arithmetic pool, including endpoint weights.
            mix = torch.logaddexp(neural + math.log1p(-w), ctw + math.log(w))
        self.pending = neural, ctw
        return mix

    def observe(self, byte):
        if not self.enabled:
            return
        if type(byte) is not int or not 0 <= byte < ALPHABET:
            raise ValueError('expected integer byte')
        if self.pending is None:
            raise RuntimeError('predict first')
        neural, ctw = self.pending
        self.ctw.observe(byte)
        # Fixed bounded Hedge logits preserve recovery after distribution shift.
        self.log_odds = max(-6.0, min(6.0, self.log_odds + self.eta *
                            (float(ctw[byte]) - float(neural[byte]))))
        self.pending = None

    def memory_bytes(self):
        return 0 if self.ctw is None else self.ctw.memory_bytes() + 8192
