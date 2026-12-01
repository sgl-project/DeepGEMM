"""CPU checks for symmetric-buffer initialization and single-rank allocation."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import torch


_spec = importlib.util.spec_from_file_location(
    'sm90_buffer', Path(__file__).resolve().parents[2] / 'deep_gemm/mega/_buffer.py')
buffers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(buffers)


class SM90BufferInitialization(unittest.TestCase):
    def test_collective_initialization_order(self):
        for size, local_single_rank in ((1, False), (4, False), (4, True)):
            with self.subTest(size=size, local_single_rank=local_single_rank):
                events = []
                buffer, handle = Mock(), object()
                group = Mock()
                group.size.return_value = size
                buffer.zero_.side_effect = lambda: events.append('zero')
                group.barrier.side_effect = lambda: events.append('barrier')
                symm_mem = Mock()
                symm_mem.empty.side_effect = lambda *a, **kw: events.append('allocate') or buffer
                symm_mem.rendezvous.side_effect = lambda *a, **kw: events.append('rendezvous') or handle
                with patch.object(torch.distributed, '_symmetric_memory', symm_mem, create=True), \
                     patch.object(torch.cuda, 'synchronize', side_effect=lambda: events.append('synchronize')), \
                     patch.object(torch, 'empty') as local_empty:
                    actual = buffers._allocate_symm_buffer(
                        group, 4096, local_single_rank=local_single_rank)
                self.assertIs(actual[0], buffer)
                self.assertIs(actual[1], handle)
                self.assertEqual(events, ['allocate', 'rendezvous', 'zero', 'barrier', 'synchronize'])
                symm_mem.empty.assert_called_once_with(4096, dtype=torch.int8, device='cuda')
                symm_mem.rendezvous.assert_called_once_with(buffer, group=group)
                local_empty.assert_not_called()

    def test_single_rank_local_allocation(self):
        buffer, group = Mock(), Mock()
        buffer.data_ptr.return_value = 1234
        group.size.return_value = 1
        symm_mem = Mock()
        with patch.object(torch.distributed, '_symmetric_memory', symm_mem, create=True), \
             patch.object(torch, 'empty', return_value=buffer) as local_empty, \
             patch.object(torch.cuda, 'synchronize') as synchronize:
            actual, handle = buffers._allocate_symm_buffer(group, 4096, local_single_rank=True)
        self.assertIs(actual, buffer)
        self.assertEqual(handle.buffer_ptrs, [1234])
        local_empty.assert_called_once_with(4096, dtype=torch.int8, device='cuda')
        symm_mem.empty.assert_not_called()
        symm_mem.rendezvous.assert_not_called()
        buffer.zero_.assert_called_once_with()
        group.barrier.assert_called_once_with()
        synchronize.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
