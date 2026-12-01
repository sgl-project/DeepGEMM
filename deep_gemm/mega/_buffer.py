"""Shared allocation and initialization for SM90 symmetric buffers."""

from types import SimpleNamespace

import torch


def _allocate_symm_buffer(group, num_bytes: int, *, local_single_rank: bool = False):
    """Initialize storage before exposing views or launching collective work.

    Legacy buffers always use symmetric allocation. Fused buffers may use local
    storage for a single rank, where no peer rendezvous is needed.
    """
    if local_single_rank and group.size() == 1:
        buffer = torch.empty(num_bytes, dtype=torch.int8, device='cuda')
        handle = SimpleNamespace(buffer_ptrs=[buffer.data_ptr()])
    else:
        from torch.distributed import _symmetric_memory as symm_mem

        buffer = symm_mem.empty(num_bytes, dtype=torch.int8, device='cuda')
        handle = symm_mem.rendezvous(buffer, group=group)
    buffer.zero_()
    group.barrier()
    torch.cuda.synchronize()
    return buffer, handle
