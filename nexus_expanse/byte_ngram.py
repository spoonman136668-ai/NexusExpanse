"""Factorized embeddings of strictly backward-looking raw-byte suffixes."""

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_ORDERS = "2,3,4"
MAX_ORDER = 8
MAX_BUCKETS = 32768
MAX_HASH_DIM = 64


def parse_orders(value):
    if isinstance(value, str):
        try:
            value = tuple(int(part) for part in value.split(","))
        except ValueError as exc:
            raise ValueError("n-gram orders must be comma-separated integers") from exc
    if (not isinstance(value, (tuple, list)) or not value
            or any(type(n) is not int or not 2 <= n <= MAX_ORDER for n in value)
            or len(set(value)) != len(value)):
        raise ValueError("n-gram orders must be unique integers from 2 to 8")
    return tuple(sorted(value))


class ByteNgramHash(nn.Module):
    def __init__(self, width, buckets, orders, dim):
        super().__init__()
        if not 1 <= buckets <= MAX_BUCKETS or not 1 <= dim <= MAX_HASH_DIM:
            raise ValueError("n-gram buckets must be in 1..32768 and width in 1..64")
        self.orders = parse_orders(orders)
        self.tail_size = self.orders[-1] - 1
        self.table = nn.Embedding(buckets, dim)
        self.projection = nn.Linear(dim, width, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    @staticmethod
    def bucket_ids(suffix, order, buckets):
        # Salt each order, then mix the packed bytes. The mask makes the shifts
        # logical and leaves a nonnegative value for remainder on every device.
        mask = (1 << 63) - 1
        folded = suffix ^ ((suffix >> 63) & 0x17BDF4A727D3C92D)
        mixed = (folded ^ (order * 0x183C31C72051D687 & mask)) & mask
        mixed = ((mixed ^ (mixed >> 29)) * 0x4F1BBCDCBFA53E0B) & mask
        return (mixed ^ (mixed >> 32)).remainder(buckets)

    def features(self, tokens):
        length = tokens.shape[-1]
        packed = tokens
        result = self.table.weight.new_zeros((*tokens.shape, self.table.embedding_dim))
        for offset in range(1, min(length, self.tail_size + 1)):
            packed = packed[..., 1:] | (tokens[..., :length - offset] << (offset * 8))
            order = offset + 1
            if order in self.orders:
                ids = self.bucket_ids(packed, order, self.table.num_embeddings)
                result = result + F.pad(self.table(ids), (0, 0, offset, 0))
        return result

    def forward(self, tokens):
        return self.gate.tanh() * self.projection(self.features(tokens))

    def last(self, suffix, position, context):
        tokens = torch.tensor([suffix], device=self.table.weight.device, dtype=torch.long)
        last = self.features(tokens)[0, -1:]
        # Match the full evaluation projection geometry, even for a short suffix.
        rows = F.pad(last, (0, 0, position, context - position - 1))
        return self.gate.tanh() * self.projection(rows)[position]
