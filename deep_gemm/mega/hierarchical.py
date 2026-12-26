"""2-level hierarchical cross-node MegaMoE over NVLink + InfiniBand/RDMA.

Enables SM10x DeepGEMM MegaMoE across two NVLink nodes (``ep_size == 2 * node_size``,
e.g. two 8-GPU NVLink nodes without cross-node NVLink) by deduplicating cross-node traffic to at most one
copy per token between twin ranks ``ep_rank ^ node_size`` and running node-local
NVLink MegaMoE on each node.

All pre/post helper kernels (ID split, 32B-aligned forward pack/unpack, BF16 add,
per-32 FP8 backward quant/dequant-add) are implemented in native CUDA, and cross-node
transport supports both:
  * **NCCL Device API GIN (GDAKI IBGDA, ``use_gin=True``)**: standalone GPU-initiated
    RDMA twin-exchange CUDA extension (``NCCL_GIN_CONNECTION_RAIL`` / ``ncclTeamRail``)
    leaving ``_C.fp8_fp4_mega_moe`` unmodified and supporting CUDA-graph-capturable
    ``shared_fn || GIN_fwd`` overlap.
  * **NCCL P2P fallback (``use_gin=False``)**: batched ``isend``/``irecv`` over the EP
    process group.

Supports complementary schedules sharing two node-local ``SymmBuffer`` instances:
  * **Single-pass** (when every twin pair satisfies ``t_loc + t_twin <= cap``):
    concatenates local and remote tokens into ``buf_loc`` for a single node-local
    MegaMoE launch while overlapping an optional ``shared_fn`` with forward RDMA.
  * **2-pass overlap (GIN)** (``use_gin=True``, when ``max_pair > cap``):
    overlaps ``Local (uniform reserved_sms across node ranks) || GIN_fwd``, then runs
    ``Remote`` on all SMs and overlaps ``shared_fn || GIN_bwd``.
  * **2-chunk interleaved pipeline (NCCL P2P)** (``pipe=True`` for large batches):
    streams ``IB fwd c0 -> IB fwd c1 -> IB bwd c0 -> IB bwd c1`` on a high-priority
    CUDA stream while overlapping Local, Remote c0, Remote c1 (reusing ``buf_loc``
    with zero extra symmetric memory), and ``shared_fn``.
  * **1-chunk overlap** (``overlap=True, pipe=False``): overlaps Local MegaMoE with
    forward RDMA and ``shared_fn`` with backward RDMA.
"""

from __future__ import annotations

import fcntl
import functools
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from .. import _C
from . import SymmBuffer, fp8_fp4_mega_moe, mega_moe_pre_dispatch


def _align_up(n: int, a: int) -> int:
    return (n + a - 1) & ~(a - 1)


def _hier_fwd_row_bytes(hidden: int, sf_row_bytes: int, num_topk: int) -> int:
    return _align_up(hidden + sf_row_bytes + num_topk * 2 + num_topk * 4, 32)


def _hier_fp8_row_bytes(hidden: int) -> int:
    return _align_up(hidden + (hidden // 32) * 2, 32)


def _comm_src_dir() -> Path:
    return Path(__file__).resolve().parent.parent / 'include' / 'deep_gemm' / 'comm'


def _jit_cache_root() -> Path:
    env_dir = os.environ.get('DG_JIT_CACHE_DIR', '')
    base = Path(env_dir) if env_dir else (Path.home() / '.cache' / 'deep_gemm')
    return base / 'hier_cuda_ext'


def _cuda_arch_strings() -> Tuple[str, str]:
    major, minor = torch.cuda.get_device_capability()
    if major >= 9:
        return f'sm_{major}{minor}a', f'{major}.{minor}a'
    return f'sm_{major}{minor}', f'{major}.{minor}'


def _find_nccl_dirs() -> Tuple[str, str]:
    import nvidia.nccl  # type: ignore[import-untyped]

    base = Path(nvidia.nccl.__path__[0])
    inc = base / 'include'
    lib = base / 'lib'
    if not (inc / 'nccl_device.h').is_file():
        raise RuntimeError(
            f'NCCL Device API header nccl_device.h not found under {inc}'
        )
    if not (lib / 'libnccl.so.2').is_file():
        raise RuntimeError(f'libnccl.so.2 not found under {lib}')
    return str(inc), str(lib)


@functools.lru_cache(maxsize=1)
def _load_hier_cuda_ext():
    from torch.utils.cpp_extension import load as load_cpp_ext

    src = _comm_src_dir() / 'hier_mega_moe_kernels.cu'
    if not src.is_file():
        raise RuntimeError(f'Hierarchical MegaMoE CUDA source not found: {src}')

    arch_flag, arch_list = _cuda_arch_strings()
    key = hashlib.sha256(
        src.read_bytes() + arch_flag.encode() + torch.__version__.encode()
    ).hexdigest()[:12]
    build_dir = _jit_cache_root() / f'kernels_{arch_flag}_{key}'
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / 'build.lock'
    with open(lock_path, 'w') as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            prev_arch = os.environ.get('TORCH_CUDA_ARCH_LIST')
            os.environ['TORCH_CUDA_ARCH_LIST'] = arch_list
            try:
                return load_cpp_ext(
                    name=f'dg_hier_mega_moe_kernels_{key}',
                    sources=[str(src)],
                    extra_cflags=['-O3', '-std=c++20'],
                    extra_cuda_cflags=[
                        '-O3',
                        '-std=c++20',
                        '--expt-relaxed-constexpr',
                        f'-arch={arch_flag}',
                    ],
                    build_directory=str(build_dir),
                    verbose=False,
                )
            finally:
                if prev_arch is None:
                    os.environ.pop('TORCH_CUDA_ARCH_LIST', None)
                else:
                    os.environ['TORCH_CUDA_ARCH_LIST'] = prev_arch
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


@functools.lru_cache(maxsize=1)
def _load_hier_gin_ext():
    from torch.utils.cpp_extension import load as load_cpp_ext

    src = _comm_src_dir() / 'hier_mega_moe_gin.cu'
    if not src.is_file():
        raise RuntimeError(f'Hierarchical MegaMoE GIN CUDA source not found: {src}')

    nccl_inc, nccl_lib = _find_nccl_dirs()
    arch_flag, arch_list = _cuda_arch_strings()
    key = hashlib.sha256(
        src.read_bytes()
        + arch_flag.encode()
        + nccl_inc.encode()
        + torch.__version__.encode()
    ).hexdigest()[:12]
    build_dir = _jit_cache_root() / f'gin_{arch_flag}_{key}'
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / 'build.lock'
    with open(lock_path, 'w') as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            prev_arch = os.environ.get('TORCH_CUDA_ARCH_LIST')
            os.environ['TORCH_CUDA_ARCH_LIST'] = arch_list
            try:
                return load_cpp_ext(
                    name=f'dg_hier_mega_moe_gin_{key}',
                    sources=[str(src)],
                    extra_include_paths=[nccl_inc],
                    extra_cflags=['-O3', '-std=c++20'],
                    extra_cuda_cflags=[
                        '-O3',
                        '-std=c++20',
                        '--expt-relaxed-constexpr',
                        f'-arch={arch_flag}',
                    ],
                    extra_ldflags=[
                        f'-L{nccl_lib}',
                        f'-Wl,-rpath,{nccl_lib}',
                        '-l:libnccl.so.2',
                    ],
                    build_directory=str(build_dir),
                    verbose=False,
                )
            finally:
                if prev_arch is None:
                    os.environ.pop('TORCH_CUDA_ARCH_LIST', None)
                else:
                    os.environ['TORCH_CUDA_ARCH_LIST'] = prev_arch
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def _hier_split_ids(
    ids: torch.Tensor,
    loc_out: torch.Tensor,
    rem_out: torch.Tensor,
    local_lo: int,
    local_hi: int,
    remote_lo: int,
    remote_hi: int,
) -> None:
    if ids.numel() <= 0:
        return
    _load_hier_cuda_ext().split_ids(
        ids, loc_out, rem_out, local_lo, local_hi, remote_lo, remote_hi
    )


def _hier_pack_fwd(
    dst_u8: torch.Tensor,
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    rem_ids_i16: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    src_row_start: int,
    dst_row_start: int,
    count: int,
    hidden: int,
    sf_row_bytes: int,
    num_topk: int,
    fwd_row_bytes: int,
    compute_ctas: int = 64,
) -> int:
    if count <= 0:
        return 0
    _load_hier_cuda_ext().pack_fwd(
        dst_u8,
        x_fp8.view(torch.uint8),
        x_sf.view(torch.uint8),
        rem_ids_i16,
        topk_w,
        src_row_start,
        dst_row_start,
        count,
        hidden,
        sf_row_bytes,
        num_topk,
        fwd_row_bytes,
        compute_ctas,
    )
    return count * fwd_row_bytes


def _hier_unpack_fwd(
    src_u8: torch.Tensor,
    dst_x: torch.Tensor,
    dst_sf: torch.Tensor,
    dst_ids: torch.Tensor,
    dst_w: torch.Tensor,
    *,
    src_row_start: int,
    dst_row_start: int,
    count: int,
    hidden: int,
    sf_row_bytes: int,
    num_topk: int,
    fwd_row_bytes: int,
    compute_ctas: int = 64,
) -> None:
    _load_hier_cuda_ext().unpack_fwd(
        src_u8,
        dst_x.view(torch.uint8),
        dst_sf.view(torch.uint8),
        dst_ids,
        dst_w,
        src_row_start,
        dst_row_start,
        count,
        hidden,
        sf_row_bytes,
        num_topk,
        fwd_row_bytes,
        compute_ctas,
    )


def _hier_bf16_add(
    out: torch.Tensor,
    src_loc: torch.Tensor,
    src_rem: torch.Tensor,
    src_sh: Optional[torch.Tensor] = None,
    *,
    out_row_start: int = 0,
    loc_row_start: int = 0,
    rem_row_start: int = 0,
    sh_row_start: int = 0,
    count: Optional[int] = None,
    compute_ctas: int = 64,
) -> None:
    rows = out.shape[0] if count is None else count
    if rows <= 0:
        return
    _load_hier_cuda_ext().bf16_add(
        out,
        src_loc,
        src_rem,
        src_sh,
        out_row_start,
        loc_row_start,
        rem_row_start,
        sh_row_start,
        rows,
        out.shape[1],
        compute_ctas,
    )


def _hier_quant_bf16_to_fp8_g32(
    x_bf16: torch.Tensor,
    out_buf: torch.Tensor,
    *,
    src_row_start: int = 0,
    dst_row_start: int = 0,
    count: Optional[int] = None,
    fp8_row_bytes: Optional[int] = None,
    compute_ctas: int = 64,
) -> int:
    rows = x_bf16.shape[0] if count is None else count
    hidden = x_bf16.shape[1]
    assert hidden % 32 == 0
    row_b = _hier_fp8_row_bytes(hidden) if fp8_row_bytes is None else fp8_row_bytes
    if rows <= 0:
        return 0
    _load_hier_cuda_ext().quant_bf16_to_fp8_g32(
        x_bf16,
        out_buf,
        src_row_start,
        dst_row_start,
        rows,
        hidden,
        row_b,
        compute_ctas,
    )
    return rows * row_b


def _hier_dequant_fp8_g32_add_(
    dst_bf16: torch.Tensor,
    in_buf: torch.Tensor,
    src_bf16: Optional[torch.Tensor] = None,
    shared_bf16: Optional[torch.Tensor] = None,
    *,
    out_row_start: int = 0,
    loc_row_start: int = 0,
    recv_row_start: int = 0,
    sh_row_start: int = 0,
    count: Optional[int] = None,
    fp8_row_bytes: Optional[int] = None,
    compute_ctas: int = 64,
) -> None:
    rows = dst_bf16.shape[0] if count is None else count
    hidden = dst_bf16.shape[1]
    assert hidden % 32 == 0
    row_b = _hier_fp8_row_bytes(hidden) if fp8_row_bytes is None else fp8_row_bytes
    if rows <= 0:
        return
    src = dst_bf16 if src_bf16 is None else src_bf16
    _load_hier_cuda_ext().dequant_fp8_g32_add(
        dst_bf16,
        src,
        in_buf,
        shared_bf16,
        out_row_start,
        loc_row_start,
        recv_row_start,
        sh_row_start,
        rows,
        hidden,
        row_b,
        compute_ctas,
    )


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
    """Two-node hierarchical MegaMoE buffer (node-local NVLink SymmBuffers + RDMA staging).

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
        use_gin: bool = False,
        gin_ctas: Optional[int] = None,
        single_pass_only: bool = False,
        alloc_fp8_bwd: Optional[bool] = None,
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
            raise ValueError(
                f'num_experts must be even for 2-node split; got {num_experts}'
            )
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

        self._sym_extra = sym_extra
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
        self.buf_rem: Optional[SymmBuffer] = (
            None
            if single_pass_only
            else SymmBuffer(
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
        )
        self.num_max_tokens_per_rank = self.buf_loc.num_max_tokens_per_rank
        max_tokens = self.num_max_tokens_per_rank

        assert self.buf_loc.x[:1].is_contiguous(), (
            'Hierarchical MegaMoE requires contiguous buf.x'
        )
        assert self.buf_loc.x_sf[:1].is_contiguous(), (
            'Hierarchical MegaMoE requires contiguous buf.x_sf'
        )
        self.sf_row_bytes = (
            self.buf_loc.x_sf[:1].numel() * self.buf_loc.x_sf.element_size()
        )
        self.fwd_row_bytes = _hier_fwd_row_bytes(hidden, self.sf_row_bytes, num_topk)
        self.bwd_fp8_row_bytes = _hier_fp8_row_bytes(hidden)

        dev = self.buf_loc.x.device
        # High-priority stream ensures cross-node RDMA CTAs run concurrently alongside
        # persistent MegaMoE kernels when SMs are reserved.
        self.comm_stream = torch.cuda.Stream(device=dev, priority=-1)
        self.shared_stream = torch.cuda.Stream(device=dev, priority=0)
        self.ev_pack = torch.cuda.Event()
        self.ev_fwd0 = torch.cuda.Event()
        self.ev_fwd1 = torch.cuda.Event()
        self.ev_rem0 = torch.cuda.Event()
        self.ev_rem1 = torch.cuda.Event()
        self.ev_bwd0 = torch.cuda.Event()
        self.ev_bwd1 = torch.cuda.Event()
        self.ev_shared = torch.cuda.Event()

        # Pre-load native CUDA helper extension before any CUDA graph capture.
        _load_hier_cuda_ext()

        eff_gin_ctas = (
            (1 if max_tokens <= 512 else 4)
            if gin_ctas is None
            else max(1, int(gin_ctas))
        )
        eff_alloc_fp8_bwd = (
            (max_tokens >= 512) if alloc_fp8_bwd is None else bool(alloc_fp8_bwd)
        )
        self.alloc_fp8_bwd = eff_alloc_fp8_bwd
        self.gin = None
        if use_gin:
            gin_ext = _load_hier_gin_ext()
            uid_bytes: Optional[bytes] = (
                gin_ext.get_unique_id() if self.node_id == 0 else None
            )
            if cpu_group is not None:
                uid_send = torch.zeros(128, dtype=torch.uint8)
                if uid_bytes is not None:
                    uid_send.copy_(
                        torch.frombuffer(bytearray(uid_bytes), dtype=torch.uint8)
                    )
                uid_recv = [torch.zeros(128, dtype=torch.uint8) for _ in range(ep_size)]
                dist.all_gather(uid_recv, uid_send, group=cpu_group)
                pair_uid = bytes(
                    uid_recv[ep_rank if self.node_id == 0 else self.twin_ep_rank].tolist()
                )
            else:
                uid_list: list[Optional[bytes]] = [None] * ep_size
                dist.all_gather_object(uid_list, uid_bytes, group=group)
                pair_uid = uid_list[ep_rank if self.node_id == 0 else self.twin_ep_rank]
                assert pair_uid is not None
            self.gin = gin_ext.GinTwinExchange(
                pair_uid,
                self.node_id,
                2,
                max_tokens,
                hidden,
                self.sf_row_bytes,
                num_topk,
                eff_gin_ctas,
                eff_alloc_fp8_bwd,
            )
            self.fwd_send = None
            self.fwd_recv = None
            self.bwd_send = None
            self.bwd_recv = None
            self.y_for_twin = self.gin.y_for_twin()
            self.y_from_twin = self.gin.y_from_twin()
        else:
            self.fwd_send = torch.empty(
                max_tokens * self.fwd_row_bytes, dtype=torch.uint8, device=dev
            )
            self.fwd_recv = torch.empty(
                max_tokens * self.fwd_row_bytes, dtype=torch.uint8, device=dev
            )
            self.bwd_send = torch.empty(
                max_tokens * self.bwd_fp8_row_bytes, dtype=torch.uint8, device=dev
            )
            self.bwd_recv = torch.empty(
                max_tokens * self.bwd_fp8_row_bytes, dtype=torch.uint8, device=dev
            )
            self.y_for_twin = torch.empty(
                (max_tokens, hidden), dtype=torch.bfloat16, device=dev
            )
            self.y_from_twin = torch.empty(
                (max_tokens, hidden), dtype=torch.bfloat16, device=dev
            )

        self.y_dummy = torch.empty((1, hidden), dtype=torch.bfloat16, device=dev)
        self.loc_ids_buf = torch.empty(
            (max_tokens, num_topk), dtype=torch.int32, device=dev
        )
        self.rem_ids_buf = torch.empty(
            (max_tokens, num_topk), dtype=torch.int16, device=dev
        )

        # Warm RDMA transport on both default stream and comm_stream before capture.
        if self.gin is not None:
            self.gin.fwd_rdma_exchange(0, 0, 1, 0)
            with torch.cuda.stream(self.comm_stream):
                self.gin.fwd_rdma_exchange(0, 0, 1, 0)
            torch.cuda.synchronize(dev)
        else:
            ops = [
                dist.P2POp(
                    dist.isend, self.fwd_send[:1024], self.twin_global_rank, group=group
                ),
                dist.P2POp(
                    dist.irecv, self.fwd_recv[:1024], self.twin_global_rank, group=group
                ),
            ]
            for req in dist.batch_isend_irecv(ops):
                req.wait()
            with torch.cuda.stream(self.comm_stream):
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
            torch.cuda.synchronize(dev)

    def ensure_buf_rem(self) -> SymmBuffer:
        if self.buf_rem is None:
            self.buf_rem = SymmBuffer(
                self.node_group,
                self.num_experts_node,
                self.num_max_tokens_per_rank,
                self.num_topk,
                self.hidden,
                self.intermediate_hidden,
                num_shared_experts=0,
                mma_type=self.mma_type,
                activation=self.activation,
                **self._sym_extra,
            )
        return self.buf_rem

    @property
    def buffer(self) -> torch.Tensor:
        return self.buf_loc.buffer

    @property
    def nbytes(self) -> int:
        sym = self.buf_loc.buffer.nbytes + (
            self.buf_rem.buffer.nbytes if self.buf_rem is not None else 0
        )
        ids = self.loc_ids_buf.nbytes + self.rem_ids_buf.nbytes
        if self.gin is not None:
            return sym + int(self.gin.total_win_bytes()) + ids
        p2p = (
            self.fwd_send.nbytes
            + self.fwd_recv.nbytes
            + self.bwd_send.nbytes
            + self.bwd_recv.nbytes
            + self.y_for_twin.nbytes
            + self.y_from_twin.nbytes
        )
        return sym + p2p + ids

    def destroy(self) -> None:
        if self.buf_loc is not None:
            self.buf_loc.destroy()
            self.buf_loc = None
        if self.buf_rem is not None:
            self.buf_rem.destroy()
            self.buf_rem = None
        self.gin = None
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
    use_gin: bool = False,
    gin_ctas: Optional[int] = None,
    single_pass_only: bool = False,
    alloc_fp8_bwd: Optional[bool] = None,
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
        use_gin=use_gin,
        gin_ctas=gin_ctas,
        single_pass_only=single_pass_only,
        alloc_fp8_bwd=alloc_fp8_bwd,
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
    w = (
        topk_weights
        if routed_scaling_factor == 1.0
        else topk_weights * routed_scaling_factor
    )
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


def _pack_fwd(
    buf: HierarchicalSymmBuffer,
    rem_ids_i16: torch.Tensor,
    src_row_start: int,
    dst_row_start: int,
    count: int,
) -> int:
    if count <= 0:
        return 0
    if buf.gin is not None:
        buf.gin.pack_fwd(
            buf.buf_loc.x.view(torch.uint8),
            buf.buf_loc.x_sf.view(torch.uint8),
            rem_ids_i16,
            buf.buf_loc.topk_weights,
            src_row_start,
            dst_row_start,
            count,
        )
        return count * buf.fwd_row_bytes
    return _hier_pack_fwd(
        buf.fwd_send,
        buf.buf_loc.x,
        buf.buf_loc.x_sf,
        rem_ids_i16,
        buf.buf_loc.topk_weights,
        src_row_start=src_row_start,
        dst_row_start=dst_row_start,
        count=count,
        hidden=buf.hidden,
        sf_row_bytes=buf.sf_row_bytes,
        num_topk=buf.num_topk,
        fwd_row_bytes=buf.fwd_row_bytes,
    )


def _unpack_fwd(
    buf: HierarchicalSymmBuffer,
    dst_buf: SymmBuffer,
    src_row_start: int,
    dst_row_start: int,
    count: int,
) -> None:
    if buf.gin is not None:
        buf.gin.unpack_fwd(
            dst_buf.x.view(torch.uint8),
            dst_buf.x_sf.view(torch.uint8),
            dst_buf.topk_idx,
            dst_buf.topk_weights,
            src_row_start,
            dst_row_start,
            count,
        )
        return
    _hier_unpack_fwd(
        buf.fwd_recv,
        dst_buf.x,
        dst_buf.x_sf,
        dst_buf.topk_idx,
        dst_buf.topk_weights,
        src_row_start=src_row_start,
        dst_row_start=dst_row_start,
        count=count,
        hidden=buf.hidden,
        sf_row_bytes=buf.sf_row_bytes,
        num_topk=buf.num_topk,
        fwd_row_bytes=buf.fwd_row_bytes,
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
    inputs_staged: bool = False,
    fp8_bwd: bool = True,
    fp8_bwd_min_tokens: int = 512,
    single_pass: bool = True,
    overlap: bool = True,
    pipe: bool = True,
    shared_on_alt: bool = True,
    fused_fwd_max_tokens: int = 0,
    fused_bwd_max_tokens: int = 0,
    reserved_sms: Optional[int] = None,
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
        pipe: Use 2-pass Ov2 (GIN) or 2-chunk interleaved pipeline (NCCL P2P) when
            ``max_pair > cap``.
        reserved_sms: SMs reserved from persistent MegaMoE kernels during RDMA overlap
            (defaults to ``4`` for GIN and ``16`` for NCCL P2P).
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

    gin = sym_buffer.gin
    max_pair = max(
        counts[r] + counts[r ^ sym_buffer.node_size] for r in range(sym_buffer.ep_size)
    )
    use_single_pass = single_pass and max_pair <= max_t
    use_gin_all_in_one_fwd = (
        gin is not None
        and use_single_pass
        and max(t_loc, t_twin) <= fused_fwd_max_tokens
    )

    # Step 1: Split local/remote expert IDs and quantize local tokens once.
    rem_ids_i16: Optional[torch.Tensor] = None
    already_packed = False
    raw_ids_t: Optional[torch.Tensor] = None
    if t_loc > 0:
        ids_t = topk_idx[:t_loc].contiguous()
        w_t = topk_weights[:t_loc].to(torch.float32).contiguous()
        fn = _default_pre_dispatch if pre_dispatch_fn is None else pre_dispatch_fn
        if gin is not None:
            if not inputs_staged:
                fn(
                    x[:t_loc],
                    ids_t.to(torch.int32),
                    w_t,
                    sym_buffer.buf_loc,
                    routed_scaling_factor,
                )
            if use_gin_all_in_one_fwd:
                raw_ids_t = ids_t
            else:
                gin.split_and_pack_fwd(
                    ids_t,
                    sym_buffer.buf_loc.topk_idx,
                    sym_buffer.buf_loc.x.view(torch.uint8),
                    sym_buffer.buf_loc.x_sf.view(torch.uint8),
                    sym_buffer.buf_loc.topk_weights,
                    local_lo,
                    local_hi,
                    remote_lo,
                    remote_hi,
                    0,
                    0,
                    t_loc,
                    64,
                )
                already_packed = True
        else:
            ids_i32 = ids_t.to(torch.int32)
            loc_ids = sym_buffer.loc_ids_buf[:t_loc]
            rem_ids_i16 = sym_buffer.rem_ids_buf[:t_loc]
            _hier_split_ids(
                ids_i32, loc_ids, rem_ids_i16, local_lo, local_hi, remote_lo, remote_hi
            )
            if not inputs_staged:
                fn(x[:t_loc], loc_ids, w_t, sym_buffer.buf_loc, routed_scaling_factor)
            else:
                sym_buffer.buf_loc.topk_idx[:t_loc].copy_(loc_ids)
    elif node_loc_any and not use_gin_all_in_one_fwd:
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

    res_sms = (
        (4 if gin is not None else 16)
        if reserved_sms is None
        else max(0, int(reserved_sms))
    )
    capturing = torch.cuda.is_current_stream_capturing()
    cur_stream = torch.cuda.current_stream()

    # Mode A: Single-pass combined [local, remote] MegaMoE inside buf_loc.
    if use_single_pass:
        if gin is not None:
            has_pair = (t_loc > 0) or (t_twin > 0)
            if t_loc > 0 and not already_packed and not use_gin_all_in_one_fwd:
                _pack_fwd(sym_buffer, rem_ids_i16, 0, 0, t_loc)
            use_fused_fwd = (
                use_gin_all_in_one_fwd
                or max(t_loc, t_twin) <= fused_fwd_max_tokens
            )

            def _run_gin_fwd() -> None:
                if use_gin_all_in_one_fwd:
                    gin.split_pack_fwd_rdma_unpack(
                        raw_ids_t,
                        sym_buffer.buf_loc.x.view(torch.uint8),
                        sym_buffer.buf_loc.x_sf.view(torch.uint8),
                        sym_buffer.buf_loc.topk_idx,
                        sym_buffer.buf_loc.topk_weights,
                        local_lo,
                        local_hi,
                        remote_lo,
                        remote_hi,
                        0,
                        0,
                        t_loc,
                        t_loc,
                        t_twin,
                        0,
                    )
                elif use_fused_fwd:
                    gin.fwd_rdma_exchange_and_unpack(
                        sym_buffer.buf_loc.x.view(torch.uint8),
                        sym_buffer.buf_loc.x_sf.view(torch.uint8),
                        sym_buffer.buf_loc.topk_idx,
                        sym_buffer.buf_loc.topk_weights,
                        0,
                        0,
                        t_loc,
                        t_loc,
                        t_twin,
                        0,
                    )
                else:
                    gin.fwd_rdma_exchange(0, 0, t_loc, 0)
                    if t_twin > 0:
                        _unpack_fwd(sym_buffer, sym_buffer.buf_loc, 0, t_loc, t_twin)

            shared_out = None
            launched_shared_alt = False
            if has_pair and shared_fn is not None and shared_on_alt:
                sym_buffer.ev_pack.record(cur_stream)
                with torch.cuda.stream(sym_buffer.shared_stream):
                    sym_buffer.shared_stream.wait_event(sym_buffer.ev_pack)
                    shared_out = shared_fn(x)
                    if shared_out is not None:
                        shared_out.record_stream(sym_buffer.shared_stream)
                    sym_buffer.ev_shared.record(sym_buffer.shared_stream)
                launched_shared_alt = True
                _run_gin_fwd()
            elif has_pair and shared_fn is not None:
                sym_buffer.ev_pack.record(cur_stream)
                with torch.cuda.stream(sym_buffer.comm_stream):
                    sym_buffer.comm_stream.wait_event(sym_buffer.ev_pack)
                    _run_gin_fwd()
                    sym_buffer.ev_fwd0.record(sym_buffer.comm_stream)
                shared_out = shared_fn(x)
                cur_stream.wait_event(sym_buffer.ev_fwd0)
            else:
                if has_pair:
                    _run_gin_fwd()
                if shared_fn is not None:
                    shared_out = shared_fn(x)

            t_both = t_loc + t_twin
            if t_both == 0:
                sym_buffer.buf_loc.topk_idx[:1].fill_(-1)
                sym_buffer.buf_loc.topk_weights[:1].zero_()

            y_both = (
                sym_buffer.y_for_twin[:t_both] if t_both > 0 else sym_buffer.y_dummy
            )
            eff_global = max(1, (node_loc_sum + node_rem_sum + 1) // 2)
            fp8_fp4_mega_moe(
                y_both,
                l1_weights,
                l2_weights,
                sym_buffer.buf_loc,
                global_num_tokens=min(eff_global, sym_buffer.node_size * max_t),
                **mega_common,
            )

            if launched_shared_alt:
                cur_stream.wait_event(sym_buffer.ev_shared)

            if has_pair:
                use_fp8 = (
                    fp8_bwd
                    and sym_buffer.alloc_fp8_bwd
                    and max(t_loc, t_twin) >= fp8_bwd_min_tokens
                )
                sh_loc = (
                    shared_out[:t_loc]
                    if (shared_out is not None and t_loc > 0)
                    else None
                )
                if use_fp8:
                    if t_twin > 0:
                        gin.bwd_fp8_quant(sym_buffer.y_for_twin, t_loc, 0, t_twin)
                    gin.bwd_fp8_rdma_exchange(0, 0, t_twin, 16)
                    if t_loc > 0:
                        gin.bwd_fp8_dequant_add(
                            y, sym_buffer.y_for_twin, sh_loc, 0, 0, 0, 0, t_loc
                        )
                elif max(t_loc, t_twin) <= fused_bwd_max_tokens:
                    gin.bwd_bf16_rdma_exchange_and_add(
                        y, sym_buffer.y_for_twin, sh_loc, t_loc, 0, t_twin, t_loc, 16
                    )
                else:
                    gin.bwd_bf16_rdma_exchange(t_loc, 0, t_twin, 16)
                    if t_loc > 0:
                        gin.bwd_bf16_add(
                            y, sym_buffer.y_for_twin, sh_loc, 0, 0, 0, 0, t_loc
                        )
            return

        nfwd_send = _pack_fwd(sym_buffer, rem_ids_i16, 0, 0, t_loc) if t_loc > 0 else 0
        nfwd_recv = t_twin * sym_buffer.fwd_row_bytes
        has_pair = nfwd_send > 0 or nfwd_recv > 0
        shared_out = None
        if has_pair and shared_fn is not None and not capturing:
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
            if has_pair:
                _post_p2p(
                    sym_buffer,
                    sym_buffer.fwd_send[:nfwd_send] if nfwd_send > 0 else None,
                    sym_buffer.fwd_recv[:nfwd_recv] if nfwd_recv > 0 else None,
                )
            if shared_fn is not None:
                shared_out = shared_fn(x)

        t_both = t_loc + t_twin
        if t_twin > 0:
            _unpack_fwd(sym_buffer, sym_buffer.buf_loc, 0, t_loc, t_twin)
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
                    sym_buffer.y_for_twin,
                    sym_buffer.bwd_send,
                    src_row_start=t_loc,
                    dst_row_start=0,
                    count=t_twin,
                    fp8_row_bytes=sym_buffer.bwd_fp8_row_bytes,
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
                    y,
                    sym_buffer.bwd_recv,
                    src_bf16=sym_buffer.y_for_twin,
                    shared_bf16=sh_loc,
                    out_row_start=0,
                    loc_row_start=0,
                    recv_row_start=0,
                    sh_row_start=0,
                    count=t_loc,
                    fp8_row_bytes=sym_buffer.bwd_fp8_row_bytes,
                )
        else:
            _post_p2p(
                sym_buffer,
                sym_buffer.y_for_twin[t_loc : t_loc + t_twin] if t_twin > 0 else None,
                sym_buffer.y_from_twin[:t_loc] if t_loc > 0 else None,
            )
            if t_loc > 0:
                _hier_bf16_add(
                    y,
                    sym_buffer.y_for_twin,
                    sym_buffer.y_from_twin,
                    sh_loc,
                    count=t_loc,
                )
        return

    buf_rem = sym_buffer.ensure_buf_rem()

    # Mode B1: 2-pass Ov2 for GIN when max_pair > cap.
    # Pass 1 overlaps Local EP8 (uniform res_sms across all node ranks!) || GIN_fwd;
    # Pass 2 runs Remote EP8 on ALL SMs, followed by shared_fn || GIN_bwd.
    if gin is not None and (overlap or pipe) and node_loc_any and node_rem_any and not capturing:
        has_pair = t_loc > 0 or t_twin > 0
        if t_loc > 0 and not already_packed:
            _pack_fwd(sym_buffer, rem_ids_i16, 0, 0, t_loc)
        if has_pair:
            sym_buffer.ev_pack.record(cur_stream)
            with torch.cuda.stream(sym_buffer.comm_stream):
                sym_buffer.comm_stream.wait_event(sym_buffer.ev_pack)
                gin.fwd_rdma_exchange(0, 0, t_loc, 0)
                sym_buffer.ev_fwd0.record(sym_buffer.comm_stream)

        y_loc_in = y[:t_loc] if t_loc > 0 else sym_buffer.y_dummy
        with _reserve_mega_moe_sms(res_sms):
            fp8_fp4_mega_moe(
                y_loc_in,
                l1_weights,
                l2_weights,
                sym_buffer.buf_loc,
                global_num_tokens=min(
                    max(1, (node_loc_sum + 1) // 2), sym_buffer.node_size * max_t
                ),
                **mega_common,
            )

        if has_pair:
            cur_stream.wait_event(sym_buffer.ev_fwd0)
        _unpack_fwd(sym_buffer, buf_rem, 0, 0, t_twin)
        y_rem_in = sym_buffer.y_for_twin[:t_twin] if t_twin > 0 else sym_buffer.y_dummy
        fp8_fp4_mega_moe(
            y_rem_in,
            l1_weights,
            l2_weights,
            buf_rem,
            global_num_tokens=min(
                max(1, (node_rem_sum + 1) // 2), sym_buffer.node_size * max_t
            ),
            **mega_common,
        )

        use_fp8 = (
            fp8_bwd
            and sym_buffer.alloc_fp8_bwd
            and max(t_loc, t_twin) >= fp8_bwd_min_tokens
        )
        if use_fp8 and t_twin > 0:
            gin.bwd_fp8_quant(sym_buffer.y_for_twin, 0, 0, t_twin)

        shared_out = None
        if has_pair and shared_fn is not None:
            sym_buffer.ev_rem0.record(cur_stream)
            with torch.cuda.stream(sym_buffer.comm_stream):
                sym_buffer.comm_stream.wait_event(sym_buffer.ev_rem0)
                if use_fp8:
                    gin.bwd_fp8_rdma_exchange(0, 0, t_twin, 16)
                else:
                    gin.bwd_bf16_rdma_exchange(0, 0, t_twin, 16)
                sym_buffer.ev_bwd0.record(sym_buffer.comm_stream)
            shared_out = shared_fn(x)
            cur_stream.wait_event(sym_buffer.ev_bwd0)
        else:
            if has_pair:
                if use_fp8:
                    gin.bwd_fp8_rdma_exchange(0, 0, t_twin, 16)
                else:
                    gin.bwd_bf16_rdma_exchange(0, 0, t_twin, 16)
            if shared_fn is not None:
                shared_out = shared_fn(x)

        if t_loc > 0:
            sh_loc = shared_out[:t_loc] if shared_out is not None else None
            if use_fp8:
                gin.bwd_fp8_dequant_add(y, y, sh_loc, 0, 0, 0, 0, t_loc)
            else:
                gin.bwd_bf16_add(y, y, sh_loc, 0, 0, 0, 0, t_loc)
        return

    # Mode B2: 2-chunk interleaved RDMA/MegaMoE pipeline (NCCL P2P).
    if gin is None and pipe and node_loc_any and node_rem_any and not capturing:
        t_loc0 = t_loc // 2
        t_loc1 = t_loc - t_loc0
        t_twin0 = t_twin // 2
        t_twin1 = t_twin - t_twin0
        rem_counts = counts[rem_start : rem_start + sym_buffer.node_size]
        node_rem0_sum = sum(c // 2 for c in rem_counts)
        node_rem1_sum = sum(c - (c // 2) for c in rem_counts)

        s0 = _pack_fwd(sym_buffer, rem_ids_i16, 0, 0, t_loc0) if t_loc0 > 0 else 0
        s1 = (
            _pack_fwd(sym_buffer, rem_ids_i16, t_loc0, t_loc0, t_loc1)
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
        with _reserve_mega_moe_sms(res_sms):
            fp8_fp4_mega_moe(
                y_loc_in,
                l1_weights,
                l2_weights,
                sym_buffer.buf_loc,
                global_num_tokens=min(
                    max(1, (node_loc_sum + 1) // 2), sym_buffer.node_size * max_t
                ),
                **mega_common,
            )

        bs0 = 0
        br0 = t_loc0 * sym_buffer.bwd_fp8_row_bytes
        if node_rem0_sum > 0:
            cur_stream.wait_event(sym_buffer.ev_fwd0)
            _unpack_fwd(sym_buffer, sym_buffer.buf_rem, 0, 0, t_twin0)
            y_rem0 = (
                sym_buffer.y_for_twin[:t_twin0] if t_twin0 > 0 else sym_buffer.y_dummy
            )
            with _reserve_mega_moe_sms(res_sms):
                fp8_fp4_mega_moe(
                    y_rem0,
                    l1_weights,
                    l2_weights,
                    sym_buffer.buf_rem,
                    global_num_tokens=min(
                        max(1, (node_rem0_sum + 1) // 2), sym_buffer.node_size * max_t
                    ),
                    **mega_common,
                )
            if use_fp8 and t_twin0 > 0:
                bs0 = _hier_quant_bf16_to_fp8_g32(
                    sym_buffer.y_for_twin,
                    sym_buffer.bwd_send,
                    src_row_start=0,
                    dst_row_start=0,
                    count=t_twin0,
                    fp8_row_bytes=sym_buffer.bwd_fp8_row_bytes,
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
            _unpack_fwd(sym_buffer, sym_buffer.buf_loc, t_twin0, 0, t_twin1)
            y_rem1 = (
                sym_buffer.y_for_twin[t_twin0 : t_twin0 + t_twin1]
                if t_twin1 > 0
                else sym_buffer.y_dummy
            )
            with _reserve_mega_moe_sms(res_sms):
                fp8_fp4_mega_moe(
                    y_rem1,
                    l1_weights,
                    l2_weights,
                    sym_buffer.buf_loc,
                    global_num_tokens=min(
                        max(1, (node_rem1_sum + 1) // 2), sym_buffer.node_size * max_t
                    ),
                    **mega_common,
                )
            if use_fp8 and t_twin1 > 0:
                bs1 = _hier_quant_bf16_to_fp8_g32(
                    sym_buffer.y_for_twin,
                    sym_buffer.bwd_send,
                    src_row_start=t_twin0,
                    dst_row_start=t_twin0,
                    count=t_twin1,
                    fp8_row_bytes=sym_buffer.bwd_fp8_row_bytes,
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
            if use_fp8:
                _hier_dequant_fp8_g32_add_(
                    y,
                    sym_buffer.bwd_recv,
                    src_bf16=y,
                    shared_bf16=shared_out,
                    out_row_start=0,
                    loc_row_start=0,
                    recv_row_start=0,
                    sh_row_start=0,
                    count=t_loc0,
                    fp8_row_bytes=sym_buffer.bwd_fp8_row_bytes,
                )
            else:
                _hier_bf16_add(
                    y,
                    y,
                    sym_buffer.y_from_twin,
                    shared_out,
                    out_row_start=0,
                    loc_row_start=0,
                    rem_row_start=0,
                    sh_row_start=0,
                    count=t_loc0,
                )
        cur_stream.wait_event(sym_buffer.ev_bwd1)
        if t_loc1 > 0:
            if use_fp8:
                _hier_dequant_fp8_g32_add_(
                    y,
                    sym_buffer.bwd_recv,
                    src_bf16=y,
                    shared_bf16=shared_out,
                    out_row_start=t_loc0,
                    loc_row_start=t_loc0,
                    recv_row_start=t_loc0,
                    sh_row_start=t_loc0,
                    count=t_loc1,
                    fp8_row_bytes=sym_buffer.bwd_fp8_row_bytes,
                )
            else:
                _hier_bf16_add(
                    y,
                    y,
                    sym_buffer.y_from_twin,
                    shared_out,
                    out_row_start=t_loc0,
                    loc_row_start=t_loc0,
                    rem_row_start=t_loc0,
                    sh_row_start=t_loc0,
                    count=t_loc1,
                )
        return

    # Mode C: 2-pass (with optional 1-chunk Local||fwd and shared_fn||bwd overlap).
    nfwd_send = (
        t_loc * sym_buffer.fwd_row_bytes
        if already_packed
        else (_pack_fwd(sym_buffer, rem_ids_i16, 0, 0, t_loc) if t_loc > 0 else 0)
    )
    nfwd_recv = t_twin * sym_buffer.fwd_row_bytes
    has_pair = nfwd_send > 0 or nfwd_recv > 0
    do_overlap = overlap and node_loc_any and not capturing

    if do_overlap:
        if has_pair:
            sym_buffer.ev_pack.record(cur_stream)
            with torch.cuda.stream(sym_buffer.comm_stream):
                sym_buffer.comm_stream.wait_event(sym_buffer.ev_pack)
                if gin is not None:
                    gin.fwd_rdma_exchange(0, 0, t_loc, 0)
                else:
                    _post_p2p(
                        sym_buffer,
                        sym_buffer.fwd_send[:nfwd_send] if nfwd_send > 0 else None,
                        sym_buffer.fwd_recv[:nfwd_recv] if nfwd_recv > 0 else None,
                    )
                sym_buffer.ev_fwd0.record(sym_buffer.comm_stream)
        y_loc_in = y[:t_loc] if t_loc > 0 else sym_buffer.y_dummy
        with _reserve_mega_moe_sms(res_sms):
            fp8_fp4_mega_moe(
                y_loc_in,
                l1_weights,
                l2_weights,
                sym_buffer.buf_loc,
                global_num_tokens=min(
                    max(1, (node_loc_sum + 1) // 2), sym_buffer.node_size * max_t
                ),
                **mega_common,
            )
        if has_pair:
            cur_stream.wait_event(sym_buffer.ev_fwd0)
    else:
        if has_pair:
            if gin is not None:
                gin.fwd_rdma_exchange(0, 0, t_loc, 0)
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
                global_num_tokens=None
                if capturing
                else min(max(1, (node_loc_sum + 1) // 2), sym_buffer.node_size * max_t),
                **mega_common,
            )

    if node_rem_any:
        _unpack_fwd(sym_buffer, buf_rem, 0, 0, t_twin)
        y_rem_in = sym_buffer.y_for_twin[:t_twin] if t_twin > 0 else sym_buffer.y_dummy
        fp8_fp4_mega_moe(
            y_rem_in,
            l1_weights,
            l2_weights,
            buf_rem,
            global_num_tokens=None
            if capturing
            else min(max(1, (node_rem_sum + 1) // 2), sym_buffer.node_size * max_t),
            **mega_common,
        )

    use_fp8 = (
        fp8_bwd
        and (gin is None or sym_buffer.alloc_fp8_bwd)
        and not capturing
        and max(t_loc, t_twin) >= fp8_bwd_min_tokens
    )
    if use_fp8:
        if gin is not None:
            if t_twin > 0:
                gin.bwd_fp8_quant(sym_buffer.y_for_twin, 0, 0, t_twin)
        else:
            nb_send = (
                _hier_quant_bf16_to_fp8_g32(
                    sym_buffer.y_for_twin,
                    sym_buffer.bwd_send,
                    src_row_start=0,
                    dst_row_start=0,
                    count=t_twin,
                    fp8_row_bytes=sym_buffer.bwd_fp8_row_bytes,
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
    can_overlap_bwd_sh = has_pair and shared_fn is not None and (
        gin is not None or not capturing
    )
    if can_overlap_bwd_sh:
        sym_buffer.ev_rem0.record(cur_stream)
        with torch.cuda.stream(sym_buffer.comm_stream):
            sym_buffer.comm_stream.wait_event(sym_buffer.ev_rem0)
            if gin is not None:
                if use_fp8:
                    gin.bwd_fp8_rdma_exchange(0, 0, t_twin, 16)
                else:
                    gin.bwd_bf16_rdma_exchange(0, 0, t_twin, 16)
            else:
                _post_p2p(sym_buffer, send_t, recv_t)
            sym_buffer.ev_bwd0.record(sym_buffer.comm_stream)
        shared_out = shared_fn(x)
        cur_stream.wait_event(sym_buffer.ev_bwd0)
    else:
        if has_pair:
            if gin is not None:
                if use_fp8:
                    gin.bwd_fp8_rdma_exchange(0, 0, t_twin, 16)
                else:
                    gin.bwd_bf16_rdma_exchange(0, 0, t_twin, 16)
            else:
                _post_p2p(sym_buffer, send_t, recv_t)
        if shared_fn is not None:
            shared_out = shared_fn(x)

    if t_loc > 0:
        sh_loc = shared_out[:t_loc] if shared_out is not None else None
        if use_fp8:
            if gin is not None:
                gin.bwd_fp8_dequant_add(y, y, sh_loc, 0, 0, 0, 0, t_loc)
            else:
                _hier_dequant_fp8_g32_add_(
                    y,
                    sym_buffer.bwd_recv,
                    src_bf16=y,
                    shared_bf16=sh_loc,
                    out_row_start=0,
                    loc_row_start=0,
                    recv_row_start=0,
                    sh_row_start=0,
                    count=t_loc,
                    fp8_row_bytes=sym_buffer.bwd_fp8_row_bytes,
                )
        else:
            if gin is not None:
                gin.bwd_bf16_add(y, y, sh_loc, 0, 0, 0, 0, t_loc)
            else:
                _hier_bf16_add(y, y, sym_buffer.y_from_twin, sh_loc, count=t_loc)
