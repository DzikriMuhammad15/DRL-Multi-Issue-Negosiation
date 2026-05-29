from dataclasses import dataclass
from typing import Any

@dataclass
class Step:
    """
    Representasi satu langkah dalam trajectory.
    """
    state: Any
    action: Any
    utility: Any
    value: Any
    q_value: Any
    log_prob: Any
    next_state: Any
