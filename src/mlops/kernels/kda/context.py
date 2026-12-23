"""Packed KDA boundary states using FLA's affine transition kernels.

FLA imports are local to CUDA execution. Only the process group geometry is
static. The sequence and rank intervals in edges are runtime device data.
"""

import torch
import torch.distributed as dist
import triton


class BoundaryStates:
    def __init__(self, edges, group):
        self.first, self.last = edges[:2], edges[2:4]
        self.peers = edges[4:]
        self.group = group

    def _merge(self, transition, *, forward):
        from fla.ops.cp.chunk_delta_h import merge_fwd_bwd_kernel

        size, rank = dist.get_world_size(self.group), dist.get_rank(self.group)
        heads, width, total = transition.shape
        values = total - width
        peers = transition.new_empty(size, heads, width, total)
        work = dist.all_gather_single(
            peers.flatten(0, 1), transition, group=self.group, async_op=True
        )
        work.wait()
        # Fold from the outermost peer towards us. Zero maps remove every
        # contribution before the current document. The loop bound stays
        # independent of the pack, even for an exact cut between documents.
        ids = torch.arange(size, device=peers.device)
        outside = ids < self.peers[:1] if forward else ids > self.peers[1:]
        peers.masked_fill_(outside[:, None, None, None], 0)
        result = transition.new_empty(heads, width, values)

        def grid(meta):
            return triton.cdiv(values, meta["BV"]), heads

        merge_fwd_bwd_kernel[grid](
            h=result,
            ag_hm=peers,
            pre_or_post_num_ranks=rank if forward else size - 1 - rank,
            rank=rank,
            seq_offsets=None,
            init_offsets=None,
            h0_seq_ids=None,
            h0=None,
            HV=heads,
            K=width,
            V=values,
            BK=triton.next_power_of_2(width),
            FORWARD=forward,
            INTRACARD_MODE=False,
            NUM_SEQ_ENTRIES=0,
            STATE_V_FIRST=False,
        )
        return result

    def forward(self, k, w, u, g):
        from fla.ops.cp.chunk_delta_h import pre_process_fwd_kernel_merged

        _, tokens, heads, width = k.shape
        values = u.shape[-1]
        transition = k.new_empty(heads, width, width + values, dtype=torch.float32)
        grid = (triton.cdiv(values, 64) + triton.cdiv(width, 64), heads)
        pre_process_fwd_kernel_merged[grid](
            k=k,
            v=u,
            w=w,
            g=None,
            gk=g,
            bg=None,
            u=u,
            hm=transition,
            cu_seqlens=self.last,
            T=tokens,
            H=heads,
            HV=heads,
            K=width,
            V=values,
            BT=64,
            BK1=triton.next_power_of_2(width),
            BLOCK_SIZE=64,
            MULTI_SEQS=False,
        )
        return self._merge(transition, forward=True)

    def backward(self, q, k, w, g, dy, dv, scale):
        from fla.ops.cp.chunk_delta_h import pre_process_bwd_kernel_merged

        _, tokens, heads, width = k.shape
        values = dy.shape[-1]
        transition = q.new_empty(heads, width, width + values, dtype=torch.float32)
        grid = (triton.cdiv(values, 64) + triton.cdiv(width, 64), heads)
        pre_process_bwd_kernel_merged[grid](
            q=q,
            k=k,
            w=w,
            g=None,
            gk=g,
            do=dy,
            dhm=transition,
            dv=dv,
            cu_seqlens=self.first,
            scale=scale,
            T=tokens,
            H=heads,
            HV=heads,
            K=width,
            V=values,
            BT=64,
            BK1=triton.next_power_of_2(width),
            BLOCK_SIZE=64,
            USE_BG=False,
        )
        return self._merge(transition, forward=False)
