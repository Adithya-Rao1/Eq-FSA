"""One seed scheme for every table: realization i uses base_seed + i * STRIDE, and every variant sees the same seeds."""
from typing import List, Optional, Sequence

STRIDE = 7919


def realization_seeds(base_seed: int, num_realizations: int, explicit: Optional[Sequence[int]] = None) -> List[int]:
    if explicit:
        return list(explicit)
    return [base_seed + i * STRIDE for i in range(num_realizations)]
