"""Device-resident migration control state. One ordered stream per instance."""
import torch

from .. import _C
from ._buffer import _allocate_symm_buffer


class _MigrationPlanner:
    def __init__(self, group, experts: int, q: int):
        self.group, self.experts, self.q = group, experts, q
        self.rank, self.ranks = group.rank(), group.size()
        r = self.ranks
        if not (2 <= r <= 16 and 0 < experts <= 2048 and experts % r == 0 and q in (2, 4)):
            raise ValueError("Expected 2..16 ranks, divisible expert count in 1..2048, and Q=2 or 4")
        size = 2 * r * experts * 4
        self.storage, self.handle = _allocate_symm_buffer(group, size + 2 * r * 4)
        self.hist = self.storage[:size].view(torch.int32).view(2, r, experts)
        self.ready = self.storage[size:].view(torch.uint32).view(2, r)
        self.hist_ptrs = list(self.handle.buffer_ptrs)
        self.ready_ptrs = [p + size for p in self.hist_ptrs]
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, device=self.storage.device, dtype=dtype)
        self.local = zeros(experts)
        self.epoch = zeros(1, torch.uint32)
        self.fast = zeros(experts)
        self.cuts = zeros((experts, r, 3))
        self.recv = zeros((2, r, experts // r + q), torch.uint64)
        self.meta = zeros(2 + 3 * r * q)
        self.sent = zeros(r * q, torch.uint32)
        self.secondary = zeros((2, 2, q), torch.float32)

    def pre_dispatch(self, x, ids, weights, buf_x, buf_sf, buf_ids, buf_weights,
                     tokens, group_size=128, scale=1.0):
        _C.mega_moe_pre_dispatch_sm90_with_hist(
            x, ids, weights, buf_x, buf_sf, buf_ids, buf_weights, tokens, group_size,
            float(scale), self.local)

    def plan(self, block_m, scales=None):
        _C.plan_sm90_dynamic_migration(
            self.hist, self.ready, self.local, self.epoch,
            self.fast, self.cuts, self.recv, self.meta, self.sent, scales,
            self.secondary if scales is not None else None, self.hist_ptrs, self.ready_ptrs,
            self.rank, block_m, self.q)


class SM90DynamicMigrationState:
    """Single-node EP migration scratch shared by layers on one ordered stream.

    Pass this instance and the same collective num_tokens_bound to both
    mega_moe_pre_dispatch_sm90 and the fused operator. None always plans,
    including on empty ranks. Gather secondary scales for each MXFP4 layer
    once before capture. Refresh them collectively after changing weights.
    """
    def __init__(self, group, sym_buffer, l1_weights_sample, l2_weights_sample,
                 num_borrowed_slots=2, min_tokens=512):
        q = num_borrowed_slots
        if group is not sym_buffer.group or group.size() not in (2, 4, 8):
            raise ValueError("Expected the same single-node EP2/4/8 group as the buffer")
        if q not in (2, 4) or q != sym_buffer.num_borrowed_slots or min_tokens < 0:
            raise ValueError("Expected Q=2 or 4 matching the symmetric buffer and a nonnegative threshold")
        if torch.cuda.get_device_capability()[0] != 9:
            raise ValueError("Dynamic migration is only supported on SM90")
        self.group, self.sym_buffer, self.q = group, sym_buffer, q
        self.min_tokens = min_tokens
        self._scales = {}
        self._signature = self._layout(l1_weights_sample, l2_weights_sample)
        self.planner = _MigrationPlanner(group, sym_buffer.num_experts, q)
        stride = sum((q*size + 1023)//1024 * 1024 for _, _, size in self._signature)
        # Suballocations (notably NVSHMEM) need not start on a KiB boundary.
        # Peer mappings preserve the page offset. Align every peer's bank
        # independently and retain the original allocation and rendezvous.
        size = 2 * stride + 2 * q * 4
        self.storage, self.handle = _allocate_symm_buffer(group, size + 1023)
        self.bank_ptrs = [(p + 1023) // 1024 * 1024 for p in self.handle.buffer_ptrs]
        self.ready_ptrs = [p + 2 * stride for p in self.bank_ptrs]
        offset = self.bank_ptrs[group.rank()] - self.storage.data_ptr()
        if not 0 <= offset < 1024:
            raise RuntimeError("Unexpected symmetric memory mapping for the local rank")
        aligned = self.storage.narrow(0, offset, size)
        self.banks = aligned[:2 * stride].view(torch.uint8).view(2, stride)
        self.ready = aligned[2 * stride:].view(torch.uint32).view(2, q)

    def _layout(self, l1, l2):
        n = self.sym_buffer.num_experts // self.group.size()
        if len(l1) not in (2, 3) or len(l2) != len(l1):
            raise ValueError("Expected a pair of FP8 tuples or MXFP4 triples")
        planes = (*l1[:2], *l2[:2])
        if any(t.device != self.sym_buffer.buffer.device or not t.is_contiguous()
               or t.shape[0] != n or t.nbytes % (16*n) or t.data_ptr() % 16 for t in planes):
            raise ValueError("Migration requires contiguous, vector-aligned local expert planes")
        return tuple((t.dtype, tuple(t.shape), t.nbytes // n) for t in planes)

    def gather_secondary_scales(self, l1_secondary, l2_secondary):
        """Collect per-expert scale pairs in global expert order, outside the hot path."""
        n = self.sym_buffer.num_experts // self.group.size()
        pair = (l1_secondary, l2_secondary)
        if any(t.shape != (n,) or t.dtype != torch.float32 or t.device != self.banks.device for t in pair):
            raise ValueError("Expected two CUDA FP32 secondary vectors of native expert count")
        local = torch.stack(pair, dim=1)
        merged = torch.empty((self.sym_buffer.num_experts, 2), device=local.device, dtype=local.dtype)
        torch.distributed.all_gather_into_tensor(merged, local, group=self.group)
        self._scales[tuple(t.data_ptr() for t in pair)] = (pair, merged)
        return merged

    def active(self, bound, tokens):
        if bound is None:
            return True
        if type(bound) is not int or not tokens <= bound <= self.sym_buffer.num_max_tokens_per_rank:
            raise ValueError("Expected a common num_tokens_bound covering all ranks within capacity")
        return bound > self.min_tokens

    def pre_dispatch(self, x, ids, weights, tokens, group_size, scale):
        self.planner.pre_dispatch(x, ids, weights, *self.sym_buffer.migration_views[:4], tokens, group_size, scale)

    def launch(self, y, l1, l2, buf, stats, recipe, activation, clamp, fast_math, bound):
        if buf is not self.sym_buffer or self._layout(l1, l2) != self._signature:
            raise ValueError("Buffer or weight layout differs from the migration state")
        mx = len(l1) == 3
        scales = None
        if mx:
            key = (l1[2].data_ptr(), l2[2].data_ptr())
            if key not in self._scales:
                raise ValueError("Call gather_secondary_scales for this layer before using migration")
            scales = self._scales[key][1]
        sizing_rows = bound or buf.num_max_tokens_per_rank
        block_m = _C.get_block_m_for_sm90_fp8_fp4_mega_moe(
            self.group.size(), buf.num_experts, self.q, sizing_rows,
            buf.num_topk, buf.hidden, buf.intermediate_hidden, buf.l2_act_sf_gran_k, mx, l1[0].dim() == 4)
        op = (_C.sm90_fp8_mxfp4_mega_moe_with_migration if mx else
              _C.sm90_fp8_fp4_mega_moe_with_migration)
        p = self.planner
        p.plan(block_m, scales)
        op(y, *l1, *l2, stats, buf.buffer, buf.handle.buffer_ptrs,
           self.group.rank(), buf.num_max_tokens_per_rank, buf.num_experts, buf.num_topk,
           recipe, activation, clamp, fast_math, buf.migration_ring, bound or 0,
           buf.migration_lag, buf.l2_act_sf_gran_k, self.banks, self.ready, self.bank_ptrs,
           self.ready_ptrs, p.fast, p.cuts, p.recv, p.meta, p.sent, p.epoch, p.hist, p.secondary, block_m,
           buf.num_ring_tokens)
