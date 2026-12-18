"""2-level hierarchical cross-node MegaMoE over NVLink + InfiniBand/RDMA.

Enables SM10x DeepGEMM MegaMoE across two NVLink nodes (``ep_size == 2 * node_size``,
e.g. 2 x 8 HGX without MNNVL/IMEX) by deduplicating cross-node traffic to at most one
copy per token between twin ranks ``ep_rank ^ node_size`` and running node-local
NVLink MegaMoE on each node.

Supports three complementary schedules sharing two node-local ``SymmBuffer`` instances:
  * **Single-pass** (when every twin pair satisfies ``t_loc + t_twin <= cap``):
    concatenates local and remote tokens into ``buf_loc`` for a single node-local
    MegaMoE launch (1x expert weight reads, 2x per-expert M, 1x NVLink barrier)
    while overlapping an optional ``shared_fn`` with forward RDMA.
  * **2-chunk interleaved pipeline** (``pipe=True`` for large prefill batches):
    streams ``IB fwd c0 -> IB fwd c1 -> IB bwd c0 -> IB bwd c1`` back-to-back on a
    high-priority CUDA stream while overlapping Local, Remote c0, Remote c1 (reusing
    ``buf_loc`` after c0's intra-node barrier with zero extra symmetric memory), and
    ``shared_fn``.
  * **1-chunk overlap** (``overlap=True, pipe=False``): overlaps Local MegaMoE with
    forward RDMA and ``shared_fn`` with backward RDMA.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None

from .. import _C
from . import SymmBuffer, fp8_fp4_mega_moe, mega_moe_pre_dispatch


if triton is not None:

    @triton.jit
    def _hier_split_ids_kernel(
        ids_ptr,
        loc_ptr,
        rem_ptr,
        n_elems,
        local_lo: tl.constexpr,
        local_hi: tl.constexpr,
        remote_lo: tl.constexpr,
        remote_hi: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        v = tl.load(ids_ptr + offs, mask=mask, other=-1)
        is_loc = (v >= local_lo) & (v < local_hi)
        is_rem = (v >= remote_lo) & (v < remote_hi)
        tl.store(loc_ptr + offs, tl.where(is_loc, v - local_lo, -1), mask=mask)
        tl.store(
            rem_ptr + offs, tl.where(is_rem, v - remote_lo, -1).to(tl.int16), mask=mask
        )

    @triton.jit
    def _hier_quant_bf16_to_fp8_g32_kernel(
        src_ptr,
        q_ptr,
        s_ptr,
        H: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        g_blk = tl.program_id(1)
        g_idx = g_blk * BLOCK_G + tl.arange(0, BLOCK_G)
        G = H // 32
        g_mask = g_idx < G
        elem_offs = g_idx[:, None] * 32 + tl.arange(0, 32)[None, :]
        e_mask = g_mask[:, None]
        x = tl.load(src_ptr + row * H + elem_offs, mask=e_mask, other=0.0).to(
            tl.float32
        )
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax / 448.0, 1e-12)
        q = tl.clamp(x / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + row * H + elem_offs, q, mask=e_mask)
        tl.store(s_ptr + row * G + g_idx, scale.to(tl.bfloat16), mask=g_mask)

    @triton.jit
    def _hier_dequant_fp8_g32_add_kernel(
        dst_ptr,
        src_ptr,
        q_ptr,
        s_ptr,
        sh_ptr,
        H: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        g_blk = tl.program_id(1)
        g_idx = g_blk * BLOCK_G + tl.arange(0, BLOCK_G)
        G = H // 32
        g_mask = g_idx < G
        s = tl.load(s_ptr + row * G + g_idx, mask=g_mask, other=0.0).to(tl.float32)[
            :, None
        ]
        elem_offs = g_idx[:, None] * 32 + tl.arange(0, 32)[None, :]
        e_mask = g_mask[:, None]
        q = tl.load(q_ptr + row * H + elem_offs, mask=e_mask, other=0.0).to(tl.float32)
        d = tl.load(src_ptr + row * H + elem_offs, mask=e_mask, other=0.0).to(
            tl.float32
        )
        acc = d + q * s
        if HAS_SHARED:
            sh = tl.load(sh_ptr + row * H + elem_offs, mask=e_mask, other=0.0).to(
                tl.float32
            )
            acc = acc + sh
        tl.store(dst_ptr + row * H + elem_offs, acc.to(tl.bfloat16), mask=e_mask)


def _hier_split_ids(
    ids: torch.Tensor,
    loc_out: torch.Tensor,
    rem_out: torch.Tensor,
    local_lo: int,
    local_hi: int,
    remote_lo: int,
    remote_hi: int,
) -> None:
    n = ids.numel()
    if n <= 0:
        return
    if triton is not None:
        _hier_split_ids_kernel[(triton.cdiv(n, 1024),)](
            ids,
            loc_out,
            rem_out,
            n,
            local_lo,
            local_hi,
            remote_lo,
            remote_hi,
            BLOCK=1024,
        )
    else:
        is_loc = (ids >= local_lo) & (ids < local_hi)
        is_rem = (ids >= remote_lo) & (ids < remote_hi)
        loc_out.copy_(torch.where(is_loc, ids - local_lo, -1))
        rem_out.copy_(torch.where(is_rem, ids - remote_lo, -1).to(torch.int16))


def _hier_quant_bf16_to_fp8_g32(x_bf16: torch.Tensor, out_buf: torch.Tensor) -> int:
    t_rows, hidden = x_bf16.shape
    assert hidden % 32 == 0
    n_q = t_rows * hidden
    n_s = t_rows * (hidden // 32) * 2
    if triton is not None:
        _hier_quant_bf16_to_fp8_g32_kernel[(t_rows, triton.cdiv(hidden // 32, 16))](
            x_bf16,
            out_buf[:n_q].view(torch.float8_e4m3fn),
            out_buf[n_q : n_q + n_s].view(torch.bfloat16),
            H=hidden,
            BLOCK_G=16,
            num_warps=4,
        )
    else:
        xg = x_bf16.float().view(t_rows, hidden // 32, 32)
        s = (xg.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
        q = (xg / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out_buf[:n_q].copy_(q.view(torch.uint8).reshape(-1))
        out_buf[n_q : n_q + n_s].copy_(
            s.to(torch.bfloat16).view(torch.uint8).reshape(-1)
        )
    return n_q + n_s


def _hier_dequant_fp8_g32_add_(
    dst_bf16: torch.Tensor,
    in_buf: torch.Tensor,
    src_bf16: Optional[torch.Tensor] = None,
    shared_bf16: Optional[torch.Tensor] = None,
) -> None:
    t_rows, hidden = dst_bf16.shape
    assert hidden % 32 == 0
    n_q = t_rows * hidden
    n_s = t_rows * (hidden // 32) * 2
    src = dst_bf16 if src_bf16 is None else src_bf16
    if triton is not None:
        _hier_dequant_fp8_g32_add_kernel[(t_rows, triton.cdiv(hidden // 32, 16))](
            dst_bf16,
            src,
            in_buf[:n_q].view(torch.float8_e4m3fn),
            in_buf[n_q : n_q + n_s].view(torch.bfloat16),
            shared_bf16 if shared_bf16 is not None else dst_bf16,
            H=hidden,
            HAS_SHARED=(shared_bf16 is not None),
            BLOCK_G=16,
            num_warps=4,
        )
    else:
        q = in_buf[:n_q].view(torch.float8_e4m3fn).view(t_rows, hidden // 32, 32).float()
        s = in_buf[n_q : n_q + n_s].view(torch.bfloat16).view(t_rows, hidden // 32, 1).float()
        acc = src.float() + (q * s).view(t_rows, hidden)
        if shared_bf16 is not None:
            acc = acc + shared_bf16.float()
        dst_bf16.copy_(acc.to(torch.bfloat16))


@contextmanager
def _reserve_mega_moe_sms(reserved_sms: int):
    if reserved_sms <= 0:
        yield
        return
    num_sms = torch.cuda.get_device_properties(device='cuda').multi_processor_count
    cur_sms = _C.get_num_sms()
    target = min(cur_sms, max(2, num_sms - reserved_sms))
    target -= target % 2
    if target == cur_sms:
        yield
        return
    _C.set_num_sms(target)
    try:
        yield
    finally:
        _C.set_num_sms(cur_sms)


class HierarchicalSymmBuffer:
    """Two-node hierarchical MegaMoE buffer (node-local NVLink SymmBuffers + RDMA P2P staging).

    Splits an EP process group of size ``2 * node_size`` into two node-local NVLink
    subgroups (``[0, node_size)`` and ``[node_size, 2 * node_size)``) and pairs each
    rank ``r`` with its cross-node twin ``r ^ node_size``.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        mma_type: str = 'fp8xfp4',
        activation: str = 'swiglu',
        recipe: Optional[Tuple[int, int, int]] = None,
        recipe_a: Optional[Tuple[int, int]] = None,
        recipe_b: Optional[Tuple[int, int]] = None,
        node_size: Optional[int] = None,
        cpu_group: Optional[dist.ProcessGroup] = None,
        node_group: Optional[dist.ProcessGroup] = None,
    ) -> None:
        ep_size = group.size()
        ep_rank = group.rank()
        if node_size is None:
            node_size = ep_size // 2
        if node_size <= 1 or ep_size != 2 * node_size:
            raise ValueError(
                f'HierarchicalSymmBuffer requires 2 nodes with ep_size == 2 * node_size '
                f'(node_size > 1); got ep_size={ep_size}, node_size={node_size}'
            )
        if num_experts % 2 != 0:
            raise ValueError(f'num_experts must be even for 2-node split; got {num_experts}')
        if mma_type not in ('fp8xfp4', 'fp8xfp8'):
            raise ValueError(
                f'HierarchicalSymmBuffer supports FP8 activation mma_type '
                f'(fp8xfp4, fp8xfp8); got {mma_type!r}'
            )

        self.group = group
        self.cpu_group = cpu_group
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.node_size = node_size
        self.node_id = ep_rank // node_size
        self.twin_ep_rank = ep_rank ^ node_size
        self.twin_global_rank = dist.get_global_rank(group, self.twin_ep_rank)

        if node_group is None:
            ranks0 = [dist.get_global_rank(group, r) for r in range(0, node_size)]
            ranks1 = [dist.get_global_rank(group, r) for r in range(node_size, ep_size)]
            g0 = dist.new_group(ranks=ranks0)
            g1 = dist.new_group(ranks=ranks1)
            node_group = g0 if self.node_id == 0 else g1
        self.node_group = node_group

        self.num_experts = num_experts
        self.num_experts_node = num_experts // 2
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.mma_type = mma_type
        self.activation = activation

        sym_extra = {}
        if recipe is not None:
            sym_extra['recipe'] = recipe
        if recipe_a is not None:
            sym_extra['recipe_a'] = recipe_a
        if recipe_b is not None:
            sym_extra['recipe_b'] = recipe_b

        self.buf_loc = SymmBuffer(
            node_group,
            self.num_experts_node,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            num_shared_experts=0,
            mma_type=mma_type,
            activation=activation,
            **sym_extra,
        )
        self.buf_rem = SymmBuffer(
            node_group,
            self.num_experts_node,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            num_shared_experts=0,
            mma_type=mma_type,
            activation=activation,
            **sym_extra,
        )
        self.num_max_tokens_per_rank = self.buf_loc.num_max_tokens_per_rank
        max_tokens = self.num_max_tokens_per_rank

        assert self.buf_loc.x[:1].is_contiguous(), 'Hierarchical MegaMoE requires contiguous buf.x'
        assert self.buf_loc.x_sf[:1].is_contiguous(), 'Hierarchical MegaMoE requires contiguous buf.x_sf'
        self.sf_row_bytes = self.buf_loc.x_sf[:1].numel() * self.buf_loc.x_sf.element_size()
        # Packed forward row: FP8 x (H) + packed x_sf + int16 remote ids + fp32 topk_weights
        self.fwd_row_bytes = hidden + self.sf_row_bytes + num_topk * 2 + num_topk * 4
        # Packed FP8 per-32 backward row: FP8 y (H) + BF16 scale (H // 32 * 2)
        self.bwd_fp8_row_bytes = hidden + (hidden // 32) * 2

        dev = self.buf_loc.x.device
        self.fwd_send = torch.empty(max_tokens * self.fwd_row_bytes, dtype=torch.uint8, device=dev)
        self.fwd_recv = torch.empty(max_tokens * self.fwd_row_bytes, dtype=torch.uint8, device=dev)
        self.bwd_send = torch.empty(max_tokens * self.bwd_fp8_row_bytes, dtype=torch.uint8, device=dev)
        self.bwd_recv = torch.empty(max_tokens * self.bwd_fp8_row_bytes, dtype=torch.uint8, device=dev)
        self.y_for_twin = torch.empty((max_tokens, hidden), dtype=torch.bfloat16, device=dev)
        self.y_from_twin = torch.empty((max_tokens, hidden), dtype=torch.bfloat16, device=dev)
        self.y_dummy = torch.empty((1, hidden), dtype=torch.bfloat16, device=dev)
        self.loc_ids_buf = torch.empty((max_tokens, num_topk), dtype=torch.int32, device=dev)
        self.rem_ids_buf = torch.empty((max_tokens, num_topk), dtype=torch.int16, device=dev)

        # High-priority stream ensures NCCL P2P CTAs are scheduled concurrently
        # alongside persistent MegaMoE kernels when SMs are reserved.
        self.comm_stream = torch.cuda.Stream(device=dev, priority=-1)
        self.ev_pack = torch.cuda.Event()
        self.ev_fwd0 = torch.cuda.Event()
        self.ev_fwd1 = torch.cuda.Event()
        self.ev_rem0 = torch.cuda.Event()
        self.ev_rem1 = torch.cuda.Event()
        self.ev_bwd0 = torch.cuda.Event()
        self.ev_bwd1 = torch.cuda.Event()

        # Pre-warm NCCL P2P channel to twin rank (default stream + comm_stream).
        ops = [
            dist.P2POp(dist.isend, self.fwd_send[:1024], self.twin_global_rank, group=group),
            dist.P2POp(dist.irecv, self.fwd_recv[:1024], self.twin_global_rank, group=group),
        ]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        with torch.cuda.stream(self.comm_stream):
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        torch.cuda.synchronize(dev)

    @property
    def buffer(self) -> torch.Tensor:
        return self.buf_loc.buffer

    @property
    def nbytes(self) -> int:
        sym = self.buf_loc.buffer.nbytes + self.buf_rem.buffer.nbytes
        p2p = (
            self.fwd_send.nbytes
            + self.fwd_recv.nbytes
            + self.bwd_send.nbytes
            + self.bwd_recv.nbytes
            + self.y_for_twin.nbytes
            + self.y_from_twin.nbytes
            + self.loc_ids_buf.nbytes
            + self.rem_ids_buf.nbytes
        )
        return sym + p2p

    def destroy(self) -> None:
        if self.buf_loc is not None:
            self.buf_loc.destroy()
            self.buf_loc = None
        if self.buf_rem is not None:
            self.buf_rem.destroy()
            self.buf_rem = None
        self.fwd_send = self.fwd_recv = None
        self.bwd_send = self.bwd_recv = None
        self.y_for_twin = self.y_from_twin = self.y_dummy = None
        self.loc_ids_buf = self.rem_ids_buf = None
        self.group = self.cpu_group = self.node_group = None


def get_hierarchical_symm_buffer_for_mega_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    mma_type: str = 'fp8xfp4',
    activation: str = 'swiglu',
    recipe: Optional[Tuple[int, int, int]] = None,
    recipe_a: Optional[Tuple[int, int]] = None,
    recipe_b: Optional[Tuple[int, int]] = None,
    node_size: Optional[int] = None,
    cpu_group: Optional[dist.ProcessGroup] = None,
    node_group: Optional[dist.ProcessGroup] = None,
) -> HierarchicalSymmBuffer:
    return HierarchicalSymmBuffer(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        mma_type=mma_type,
        activation=activation,
        recipe=recipe,
        recipe_a=recipe_a,
        recipe_b=recipe_b,
        node_size=node_size,
        cpu_group=cpu_group,
        node_group=node_group,
    )


def _pack_fwd_slice(
    buf: HierarchicalSymmBuffer,
    rem_ids_i16: torch.Tensor,
    dst_u8: torch.Tensor,
    start: int,
    count: int,
) -> int:
    if count <= 0:
        return 0
    end = start + count
    nx = count * buf.hidden
    nsf = count * buf.sf_row_bytes
    nid = count * buf.num_topk * 2
    nw = count * buf.num_topk * 4
    total = nx + nsf + nid + nw
    dst_u8[:nx].copy_(buf.buf_loc.x[start:end].view(torch.uint8).reshape(-1))
    dst_u8[nx : nx + nsf].copy_(buf.buf_loc.x_sf[start:end].view(torch.uint8).reshape(-1))
    dst_u8[nx + nsf : nx + nsf + nid].copy_(
        rem_ids_i16[start:end].view(torch.uint8).reshape(-1)
    )
    dst_u8[nx + nsf + nid : total].copy_(
        buf.buf_loc.topk_weights[start:end].view(torch.uint8).reshape(-1)
    )
    return total


def _unpack_fwd_slice(
    buf: HierarchicalSymmBuffer,
    src_u8: torch.Tensor,
    dst_buf: SymmBuffer,
    count: int,
    dst_start: int = 0,
) -> None:
    if count <= 0:
        if dst_start == 0:
            dst_buf.topk_idx[:1].fill_(-1)
            dst_buf.topk_weights[:1].zero_()
        return
    dst_end = dst_start + count
    nx = count * buf.hidden
    nsf = count * buf.sf_row_bytes
    nid = count * buf.num_topk * 2
    nw = count * buf.num_topk * 4
    dst_buf.x[dst_start:dst_end].view(torch.uint8).reshape(-1).copy_(src_u8[:nx])
    dst_buf.x_sf[dst_start:dst_end].view(torch.uint8).reshape(-1).copy_(
        src_u8[nx : nx + nsf]
    )
    dst_buf.topk_idx[dst_start:dst_end].copy_(
        src_u8[nx + nsf : nx + nsf + nid]
        .view(torch.int16)
        .view(count, buf.num_topk)
        .to(dst_buf.topk_idx.dtype)
    )
    dst_buf.topk_weights[dst_start:dst_end].view(torch.uint8).reshape(-1).copy_(
        src_u8[nx + nsf + nid : nx + nsf + nid + nw]
    )


def _post_p2p(
    buf: HierarchicalSymmBuffer,
    send_t: Optional[torch.Tensor],
    recv_t: Optional[torch.Tensor],
) -> None:
    ops = []
    if send_t is not None and send_t.numel() > 0:
        ops.append(
            dist.P2POp(dist.isend, send_t, buf.twin_global_rank, group=buf.group)
        )
    if recv_t is not None and recv_t.numel() > 0:
        ops.append(
            dist.P2POp(dist.irecv, recv_t, buf.twin_global_rank, group=buf.group)
        )
    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()


def _resolve_ep_counts(
    buf: HierarchicalSymmBuffer,
    num_tokens: int,
    ep_counts: Optional[Sequence[int]],
) -> list[int]:
    if ep_counts is not None:
        counts = [int(c) for c in ep_counts]
        if len(counts) != buf.ep_size:
            raise ValueError(
                f'ep_counts must have length ep_size={buf.ep_size}, got {len(counts)}'
            )
        return counts
    if buf.cpu_group is not None:
        send = torch.tensor([num_tokens], dtype=torch.int32)
        recv = [torch.empty(1, dtype=torch.int32) for _ in range(buf.ep_size)]
        dist.all_gather(recv, send, group=buf.cpu_group)
        return [int(t.item()) for t in recv]
    out_obj: list[Optional[int]] = [None] * buf.ep_size
    dist.all_gather_object(out_obj, int(num_tokens), group=buf.group)
    return [int(c) for c in out_obj]  # type: ignore[arg-type]


def _default_pre_dispatch(
    x: torch.Tensor,
    loc_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buf_loc: SymmBuffer,
    routed_scaling_factor: float,
) -> None:
    w = topk_weights if routed_scaling_factor == 1.0 else topk_weights * routed_scaling_factor
    mega_moe_pre_dispatch(
        x,
        loc_ids,
        w,
        buf_loc.x,
        buf_loc.x_sf,
        buf_loc.topk_idx,
        buf_loc.topk_weights,
        num_tokens=x.shape[0],
        group_size=32,
        mma_type=buf_loc.mma_type,
    )


def hierarchical_fp8_fp4_mega_moe(
    y: torch.Tensor,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    sym_buffer: HierarchicalSymmBuffer,
    *,
    ep_counts: Optional[Sequence[int]] = None,
    routed_scaling_factor: float = 1.0,
    pre_dispatch_fn: Optional[Callable] = None,
    shared_fn: Optional[Callable[[torch.Tensor], Optional[torch.Tensor]]] = None,
    fp8_bwd: bool = True,
    fp8_bwd_min_tokens: int = 512,
    single_pass: bool = True,
    overlap: bool = True,
    pipe: bool = True,
    reserved_sms: int = 16,
    recipe: Optional[Tuple[int, int, int]] = None,
    recipe_a: Optional[Tuple[int, int]] = None,
    recipe_b: Optional[Tuple[int, int]] = None,
    activation: Optional[str] = None,
    activation_clamp: Optional[float] = None,
    fast_math: Optional[bool] = None,
    weight_layout: str = 'gate_up_block8',
) -> None:
    """Execute 2-node hierarchical FP8xFP4/FP8xFP8 MegaMoE across NVLink + RDMA.

    Args:
        y: Output BF16 tensor of shape ``[num_tokens, hidden]``.
        x: Input BF16 activations of shape ``[num_tokens, hidden]``.
        topk_idx: Routed expert indices of shape ``[num_tokens, num_topk]`` (int32/int64).
        topk_weights: Routing weights of shape ``[num_tokens, num_topk]`` (float32).
        l1_weights: Node-local rank's transformed L1 ``(weight, sf)`` tuple.
        l2_weights: Node-local rank's transformed L2 ``(weight, sf)`` tuple.
        sym_buffer: ``HierarchicalSymmBuffer`` created over the 2-node EP group.
        ep_counts: Optional exact valid token count per EP rank (length ``ep_size``).
            When omitted, counts are gathered once over ``cpu_group`` or ``group``.
        routed_scaling_factor: Scalar multiplier folded into ``topk_weights``.
        pre_dispatch_fn: Optional custom pre-dispatch callable
            ``(x_valid, loc_ids, w_valid, buf_loc, routed_scaling_factor) -> None``.
        shared_fn: Optional callable ``(x) -> Optional[Tensor]`` for shared experts;
            overlapped with cross-node RDMA and fused into the final accumulation.
        fp8_bwd: Compress backward partial outputs to per-32 FP8 when
            ``max(t_loc, t_twin) >= fp8_bwd_min_tokens``.
        single_pass: Use 1-pass combined local+remote MegaMoE when every twin pair
            fits within ``num_max_tokens_per_rank``.
        overlap: Overlap Local MegaMoE with forward RDMA (and ``shared_fn`` with
            backward RDMA) in 2-pass mode.
        pipe: Use 2-chunk interleaved RDMA/MegaMoE pipeline when ``max_pair > cap``.
        reserved_sms: SMs reserved from persistent MegaMoE kernels during RDMA overlap.
    """
    num_tokens = x.shape[0]
    counts = _resolve_ep_counts(sym_buffer, num_tokens, ep_counts)
    t_loc = counts[sym_buffer.ep_rank]
    t_twin = counts[sym_buffer.twin_ep_rank]
    max_t = sym_buffer.num_max_tokens_per_rank
    if t_loc > max_t or t_twin > max_t:
        raise ValueError(
            f'Hierarchical MegaMoE token count exceeds cap={max_t}: '
            f't_loc={t_loc}, t_twin={t_twin} (rank={sym_buffer.ep_rank})'
        )

    loc_start = sym_buffer.node_id * sym_buffer.node_size
    rem_start = (1 - sym_buffer.node_id) * sym_buffer.node_size
    node_loc_sum = sum(counts[loc_start : loc_start + sym_buffer.node_size])
    node_rem_sum = sum(counts[rem_start : rem_start + sym_buffer.node_size])
    node_loc_any = node_loc_sum > 0
    node_rem_any = node_rem_sum > 0

    if t_loc < num_tokens:
        y[t_loc:num_tokens].zero_()
    if not node_loc_any and not node_rem_any:
        if shared_fn is not None:
            shared_fn(x)
        return

    local_lo = sym_buffer.node_id * sym_buffer.num_experts_node
    local_hi = local_lo + sym_buffer.num_experts_node
    remote_lo = (1 - sym_buffer.node_id) * sym_buffer.num_experts_node
    remote_hi = remote_lo + sym_buffer.num_experts_node

    # Step 1: Split local/remote expert IDs and quantize local tokens once.
    rem_ids_i16: Optional[torch.Tensor] = None
    if t_loc > 0:
        ids_t = topk_idx[:t_loc].to(torch.int32).contiguous()
        w_t = topk_weights[:t_loc].to(torch.float32).contiguous()
        loc_ids = sym_buffer.loc_ids_buf[:t_loc]
        rem_ids_i16 = sym_buffer.rem_ids_buf[:t_loc]
        _hier_split_ids(
            ids_t, loc_ids, rem_ids_i16, local_lo, local_hi, remote_lo, remote_hi
        )
        fn = _default_pre_dispatch if pre_dispatch_fn is None else pre_dispatch_fn
        fn(x[:t_loc], loc_ids, w_t, sym_buffer.buf_loc, routed_scaling_factor)
    elif node_loc_any:
        sym_buffer.buf_loc.topk_idx[:1].fill_(-1)
        sym_buffer.buf_loc.topk_weights[:1].zero_()

    mega_common: dict = {'weight_layout': weight_layout}
    if recipe is not None:
        mega_common['recipe'] = recipe
    if recipe_a is not None:
        mega_common['recipe_a'] = recipe_a
    if recipe_b is not None:
        mega_common['recipe_b'] = recipe_b
    if activation is not None:
        mega_common['activation'] = activation
    if activation_clamp is not None:
        mega_common['activation_clamp'] = activation_clamp
    if fast_math is not None:
        mega_common['fast_math'] = fast_math
    capturing = torch.cuda.is_current_stream_capturing()
    cur_stream = torch.cuda.current_stream()

    max_pair = max(
        counts[r] + counts[r ^ sym_buffer.node_size] for r in range(sym_buffer.ep_size)
    )

    # Mode A: Single-pass combined [local, remote] MegaMoE inside buf_loc (also CUDA-graph capturable).
    if single_pass and max_pair <= max_t:
        nfwd_send = (
            _pack_fwd_slice(sym_buffer, rem_ids_i16, sym_buffer.fwd_send, 0, t_loc)
            if t_loc > 0
            else 0
        )
        nfwd_recv = t_twin * sym_buffer.fwd_row_bytes
        shared_out = None
        if (nfwd_send > 0 or nfwd_recv > 0) and not capturing and shared_fn is not None:
            sym_buffer.ev_pack.record(cur_stream)
            with torch.cuda.stream(sym_buffer.comm_stream):
                sym_buffer.comm_stream.wait_event(sym_buffer.ev_pack)
                _post_p2p(
                    sym_buffer,
                    sym_buffer.fwd_send[:nfwd_send] if nfwd_send > 0 else None,
                    sym_buffer.fwd_recv[:nfwd_recv] if nfwd_recv > 0 else None,
                )
                sym_buffer.ev_fwd0.record(sym_buffer.comm_stream)
            shared_out = shared_fn(x)
            cur_stream.wait_event(sym_buffer.ev_fwd0)
        else:
            if nfwd_send > 0 or nfwd_recv > 0:
                _post_p2p(
                    sym_buffer,
                    sym_buffer.fwd_send[:nfwd_send] if nfwd_send > 0 else None,
                    sym_buffer.fwd_recv[:nfwd_recv] if nfwd_recv > 0 else None,
                )
            if shared_fn is not None:
                shared_out = shared_fn(x)

        t_both = t_loc + t_twin
        if t_twin > 0:
            _unpack_fwd_slice(
                sym_buffer,
                sym_buffer.fwd_recv[:nfwd_recv],
                sym_buffer.buf_loc,
                t_twin,
                dst_start=t_loc,
            )
        elif t_loc == 0:
            sym_buffer.buf_loc.topk_idx[:1].fill_(-1)
            sym_buffer.buf_loc.topk_weights[:1].zero_()

        y_both = sym_buffer.y_for_twin[:t_both] if t_both > 0 else sym_buffer.y_dummy
        eff_global = max(1, (node_loc_sum + node_rem_sum + 1) // 2)
        fp8_fp4_mega_moe(
            y_both,
            l1_weights,
            l2_weights,
            sym_buffer.buf_loc,
            global_num_tokens=min(eff_global, sym_buffer.node_size * max_t),
            **mega_common,
        )

        use_fp8 = fp8_bwd and max(t_loc, t_twin) >= fp8_bwd_min_tokens
        sh_loc = shared_out[:t_loc] if (shared_out is not None and t_loc > 0) else None
        if use_fp8:
            nb_send = (
                _hier_quant_bf16_to_fp8_g32(
                    sym_buffer.y_for_twin[t_loc : t_loc + t_twin], sym_buffer.bwd_send
                )
                if t_twin > 0
                else 0
            )
            nb_recv = t_loc * sym_buffer.bwd_fp8_row_bytes
            _post_p2p(
                sym_buffer,
                sym_buffer.bwd_send[:nb_send] if nb_send > 0 else None,
                sym_buffer.bwd_recv[:nb_recv] if nb_recv > 0 else None,
            )
            if t_loc > 0:
                _hier_dequant_fp8_g32_add_(
                    y[:t_loc],
                    sym_buffer.bwd_recv[:nb_recv],
                    src_bf16=sym_buffer.y_for_twin[:t_loc],
                    shared_bf16=sh_loc,
                )
        else:
            _post_p2p(
                sym_buffer,
                sym_buffer.y_for_twin[t_loc : t_loc + t_twin] if t_twin > 0 else None,
                sym_buffer.y_from_twin[:t_loc] if t_loc > 0 else None,
            )
            if t_loc > 0:
                y[:t_loc].copy_(sym_buffer.y_for_twin[:t_loc])
                y[:t_loc].add_(sym_buffer.y_from_twin[:t_loc])
                if sh_loc is not None:
                    y[:t_loc].add_(sh_loc)
        return

    # Mode B: 2-chunk interleaved RDMA/MegaMoE pipeline.
    if pipe and node_loc_any and node_rem_any and not capturing:
        t_loc0 = t_loc // 2
        t_loc1 = t_loc - t_loc0
        t_twin0 = t_twin // 2
        t_twin1 = t_twin - t_twin0
        rem_counts = counts[rem_start : rem_start + sym_buffer.node_size]
        node_rem0_sum = sum(c // 2 for c in rem_counts)
        node_rem1_sum = sum(c - (c // 2) for c in rem_counts)

        s0 = (
            _pack_fwd_slice(sym_buffer, rem_ids_i16, sym_buffer.fwd_send, 0, t_loc0)
            if t_loc0 > 0
            else 0
        )
        s1 = (
            _pack_fwd_slice(
                sym_buffer, rem_ids_i16, sym_buffer.fwd_send[s0:], t_loc0, t_loc1
            )
            if t_loc1 > 0
            else 0
        )
        r0 = t_twin0 * sym_buffer.fwd_row_bytes
        r1 = t_twin1 * sym_buffer.fwd_row_bytes
        use_fp8 = fp8_bwd and max(t_loc, t_twin) >= fp8_bwd_min_tokens

        sym_buffer.ev_pack.record(cur_stream)
        with torch.cuda.stream(sym_buffer.comm_stream):
            sym_buffer.comm_stream.wait_event(sym_buffer.ev_pack)
            _post_p2p(
                sym_buffer,
                sym_buffer.fwd_send[:s0] if s0 > 0 else None,
                sym_buffer.fwd_recv[:r0] if r0 > 0 else None,
            )
            sym_buffer.ev_fwd0.record(sym_buffer.comm_stream)
            _post_p2p(
                sym_buffer,
                sym_buffer.fwd_send[s0 : s0 + s1] if s1 > 0 else None,
                sym_buffer.fwd_recv[r0 : r0 + r1] if r1 > 0 else None,
            )
            sym_buffer.ev_fwd1.record(sym_buffer.comm_stream)

        y_loc_in = y[:t_loc] if t_loc > 0 else sym_buffer.y_dummy
        with _reserve_mega_moe_sms(reserved_sms):
            fp8_fp4_mega_moe(
                y_loc_in,
                l1_weights,
                l2_weights,
                sym_buffer.buf_loc,
                global_num_tokens=min(node_loc_sum, sym_buffer.node_size * max_t),
                **mega_common,
            )

        bs0 = 0
        br0 = t_loc0 * sym_buffer.bwd_fp8_row_bytes
        if node_rem0_sum > 0:
            cur_stream.wait_event(sym_buffer.ev_fwd0)
            _unpack_fwd_slice(
                sym_buffer, sym_buffer.fwd_recv[:r0], sym_buffer.buf_rem, t_twin0
            )
            y_rem0 = sym_buffer.y_for_twin[:t_twin0] if t_twin0 > 0 else sym_buffer.y_dummy
            with _reserve_mega_moe_sms(reserved_sms):
                fp8_fp4_mega_moe(
                    y_rem0,
                    l1_weights,
                    l2_weights,
                    sym_buffer.buf_rem,
                    global_num_tokens=min(node_rem0_sum, sym_buffer.node_size * max_t),
                    **mega_common,
                )
            if use_fp8 and t_twin0 > 0:
                bs0 = _hier_quant_bf16_to_fp8_g32(
                    sym_buffer.y_for_twin[:t_twin0], sym_buffer.bwd_send
                )
        sym_buffer.ev_rem0.record(cur_stream)

        with torch.cuda.stream(sym_buffer.comm_stream):
            sym_buffer.comm_stream.wait_event(sym_buffer.ev_rem0)
            if use_fp8:
                _post_p2p(
                    sym_buffer,
                    sym_buffer.bwd_send[:bs0] if bs0 > 0 else None,
                    sym_buffer.bwd_recv[:br0] if br0 > 0 else None,
                )
            else:
                _post_p2p(
                    sym_buffer,
                    sym_buffer.y_for_twin[:t_twin0] if t_twin0 > 0 else None,
                    sym_buffer.y_from_twin[:t_loc0] if t_loc0 > 0 else None,
                )
            sym_buffer.ev_bwd0.record(sym_buffer.comm_stream)

        bs1 = 0
        br1 = t_loc1 * sym_buffer.bwd_fp8_row_bytes
        if node_rem1_sum > 0:
            cur_stream.wait_event(sym_buffer.ev_fwd1)
            _unpack_fwd_slice(
                sym_buffer,
                sym_buffer.fwd_recv[r0 : r0 + r1],
                sym_buffer.buf_loc,
                t_twin1,
            )
            y_rem1 = (
                sym_buffer.y_for_twin[t_twin0 : t_twin0 + t_twin1]
                if t_twin1 > 0
                else sym_buffer.y_dummy
            )
            with _reserve_mega_moe_sms(reserved_sms):
                fp8_fp4_mega_moe(
                    y_rem1,
                    l1_weights,
                    l2_weights,
                    sym_buffer.buf_loc,
                    global_num_tokens=min(node_rem1_sum, sym_buffer.node_size * max_t),
                    **mega_common,
                )
            if use_fp8 and t_twin1 > 0:
                bs1 = _hier_quant_bf16_to_fp8_g32(
                    sym_buffer.y_for_twin[t_twin0 : t_twin0 + t_twin1],
                    sym_buffer.bwd_send[bs0:],
                )
        sym_buffer.ev_rem1.record(cur_stream)

        with torch.cuda.stream(sym_buffer.comm_stream):
            sym_buffer.comm_stream.wait_event(sym_buffer.ev_rem1)
            if use_fp8:
                _post_p2p(
                    sym_buffer,
                    sym_buffer.bwd_send[bs0 : bs0 + bs1] if bs1 > 0 else None,
                    sym_buffer.bwd_recv[br0 : br0 + br1] if br1 > 0 else None,
                )
            else:
                _post_p2p(
                    sym_buffer,
                    sym_buffer.y_for_twin[t_twin0 : t_twin0 + t_twin1]
                    if t_twin1 > 0
                    else None,
                    sym_buffer.y_from_twin[t_loc0 : t_loc0 + t_loc1]
                    if t_loc1 > 0
                    else None,
                )
            sym_buffer.ev_bwd1.record(sym_buffer.comm_stream)

        shared_out = shared_fn(x) if shared_fn is not None else None
        if t_loc0 > 0:
            cur_stream.wait_event(sym_buffer.ev_bwd0)
            sh0 = shared_out[:t_loc0] if shared_out is not None else None
            if use_fp8:
                _hier_dequant_fp8_g32_add_(
                    y[:t_loc0], sym_buffer.bwd_recv[:br0], shared_bf16=sh0
                )
            else:
                y[:t_loc0].add_(sym_buffer.y_from_twin[:t_loc0])
                if sh0 is not None:
                    y[:t_loc0].add_(sh0)
        cur_stream.wait_event(sym_buffer.ev_bwd1)
        if t_loc1 > 0:
            sh1 = shared_out[t_loc0 : t_loc0 + t_loc1] if shared_out is not None else None
            if use_fp8:
                _hier_dequant_fp8_g32_add_(
                    y[t_loc0 : t_loc0 + t_loc1],
                    sym_buffer.bwd_recv[br0 : br0 + br1],
                    shared_bf16=sh1,
                )
            else:
                y[t_loc0 : t_loc0 + t_loc1].add_(
                    sym_buffer.y_from_twin[t_loc0 : t_loc0 + t_loc1]
                )
                if sh1 is not None:
                    y[t_loc0 : t_loc0 + t_loc1].add_(sh1)
        return

    # Mode C: 2-pass (with optional 1-chunk Local||fwd and shared_fn||bwd overlap).
    nfwd_send = (
        _pack_fwd_slice(sym_buffer, rem_ids_i16, sym_buffer.fwd_send, 0, t_loc)
        if t_loc > 0
        else 0
    )
    nfwd_recv = t_twin * sym_buffer.fwd_row_bytes
    do_overlap = overlap and node_loc_any and (nfwd_send > 0 or nfwd_recv > 0) and not capturing

    if do_overlap:
        sym_buffer.ev_pack.record(cur_stream)
        with torch.cuda.stream(sym_buffer.comm_stream):
            sym_buffer.comm_stream.wait_event(sym_buffer.ev_pack)
            _post_p2p(
                sym_buffer,
                sym_buffer.fwd_send[:nfwd_send] if nfwd_send > 0 else None,
                sym_buffer.fwd_recv[:nfwd_recv] if nfwd_recv > 0 else None,
            )
            sym_buffer.ev_fwd0.record(sym_buffer.comm_stream)
        y_loc_in = y[:t_loc] if t_loc > 0 else sym_buffer.y_dummy
        with _reserve_mega_moe_sms(reserved_sms):
            fp8_fp4_mega_moe(
                y_loc_in,
                l1_weights,
                l2_weights,
                sym_buffer.buf_loc,
                global_num_tokens=min(node_loc_sum, sym_buffer.node_size * max_t),
                **mega_common,
            )
        cur_stream.wait_event(sym_buffer.ev_fwd0)
    else:
        _post_p2p(
            sym_buffer,
            sym_buffer.fwd_send[:nfwd_send] if nfwd_send > 0 else None,
            sym_buffer.fwd_recv[:nfwd_recv] if nfwd_recv > 0 else None,
        )
        if node_loc_any:
            y_loc_in = y[:t_loc] if t_loc > 0 else sym_buffer.y_dummy
            fp8_fp4_mega_moe(
                y_loc_in,
                l1_weights,
                l2_weights,
                sym_buffer.buf_loc,
                global_num_tokens=None if capturing else min(node_loc_sum, sym_buffer.node_size * max_t),
                **mega_common,
            )

    if node_rem_any:
        _unpack_fwd_slice(sym_buffer, sym_buffer.fwd_recv[:nfwd_recv], sym_buffer.buf_rem, t_twin)
        y_rem_in = sym_buffer.y_for_twin[:t_twin] if t_twin > 0 else sym_buffer.y_dummy
        fp8_fp4_mega_moe(
            y_rem_in,
            l1_weights,
            l2_weights,
            sym_buffer.buf_rem,
            global_num_tokens=None if capturing else min(node_rem_sum, sym_buffer.node_size * max_t),
            **mega_common,
        )

    use_fp8 = fp8_bwd and not capturing and max(t_loc, t_twin) >= fp8_bwd_min_tokens
    if use_fp8:
        nb_send = (
            _hier_quant_bf16_to_fp8_g32(
                sym_buffer.y_for_twin[:t_twin], sym_buffer.bwd_send
            )
            if t_twin > 0
            else 0
        )
        nb_recv = t_loc * sym_buffer.bwd_fp8_row_bytes
        send_t = sym_buffer.bwd_send[:nb_send] if nb_send > 0 else None
        recv_t = sym_buffer.bwd_recv[:nb_recv] if nb_recv > 0 else None
    else:
        send_t = sym_buffer.y_for_twin[:t_twin] if t_twin > 0 else None
        recv_t = sym_buffer.y_from_twin[:t_loc] if t_loc > 0 else None

    shared_out = None
    if (send_t is not None or recv_t is not None) and shared_fn is not None and not capturing:
        sym_buffer.ev_rem0.record(cur_stream)
        with torch.cuda.stream(sym_buffer.comm_stream):
            sym_buffer.comm_stream.wait_event(sym_buffer.ev_rem0)
            _post_p2p(sym_buffer, send_t, recv_t)
            sym_buffer.ev_bwd0.record(sym_buffer.comm_stream)
        shared_out = shared_fn(x)
        cur_stream.wait_event(sym_buffer.ev_bwd0)
    else:
        _post_p2p(sym_buffer, send_t, recv_t)
        if shared_fn is not None:
            shared_out = shared_fn(x)

    if t_loc > 0:
        sh_loc = shared_out[:t_loc] if shared_out is not None else None
        if use_fp8:
            _hier_dequant_fp8_g32_add_(
                y[:t_loc], sym_buffer.bwd_recv[:nb_recv], shared_bf16=sh_loc
            )
        else:
            y[:t_loc].add_(sym_buffer.y_from_twin[:t_loc])
            if sh_loc is not None:
                y[:t_loc].add_(sh_loc)
