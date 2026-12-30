"""Inference-only copy of ModernHopfield with winner-take-all value selection."""
import torch
from torch.nn import functional as F

from hflayers.modern import ModernHopfield


class HardModernHopfield(ModernHopfield):
    """Keep the original scores and checkpoint layout. Ties select the first index."""

    def forward(self, cues, memories, return_associations=False, *, values=None):
        if cues.ndim < 2 or memories.ndim not in (2, 3):
            raise ValueError("Use batched cues and shared or batched memories")
        if cues.shape[-1] != self.input_size or memories.shape[-1] != self.input_size:
            raise ValueError("Cue and memory feature dimensions must equal input_size")
        if memories.shape[-2] == 0:
            raise ValueError("At least one memory is required")
        if memories.ndim == 3 and (cues.ndim != 3 or cues.shape[0] != memories.shape[0]):
            raise ValueError("Batched memories require cues shaped (B, L, D)")
        values = memories if values is None else values
        if values.shape != memories.shape:
            raise ValueError("Key and value banks must have matching shapes")
        # Standardize using only the memory bank, never evaluation examples.
        keys = memories.index_select(-1, self.feature_indices)
        queries = cues.index_select(-1, self.feature_indices)
        center = keys.mean(dim=-2, keepdim=True)
        scale = keys.std(dim=-2, keepdim=True, unbiased=False).clamp_min(1e-3)
        queries = F.normalize(self.project_queries((queries - center) / scale), dim=-1)
        keys = F.normalize(self.project_keys((keys - center) / scale), dim=-1)
        associations = (self.beta * (queries @ keys.transpose(-1, -2))).softmax(dim=-1)
        winner = associations.argmax(dim=-1)
        if self.value_projection is not None:
            selection = F.one_hot(winner, values.shape[-2]).to(associations.dtype)
            retrieved = self.value_projection.retrieve(selection, values)
        elif values.ndim == 2:
            retrieved = values[winner]
        else:
            retrieved = values.gather(1, winner.unsqueeze(-1).expand(-1, -1, values.size(-1)))
        return (retrieved, associations) if return_associations else retrieved
