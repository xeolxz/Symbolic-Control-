# buildPartition(min_xi, max_xi)            -> np.ndarray[int] |    Matrix of states
# q(x: Tuple[float, float, float])          -> int             |
# q_inv(xi: int)                            -> Tuple[float, float, float]

# buildControlSet(min_ui, max_ui, N_u_i)    -> np.ndarray      |    Matrix of actions
# p(sigma: int)                             -> Tuple[float, float] 
# p_inv(u: Tuple[float, float])             -> int

import math
from typing import Tuple
from abstraction import q, q_inv, p_inv

def transition(state_symb: int, label_symb: Tuple[float, float]) -> int:
    """Compute the symbolic state reachable by using label as alphabet symbol

    Args:
        state: The symbolic state from which to apply the transition.
        label: The symbolic label with which to apply the transition.

    Returns:
        The next state.
    
    Throws:
        InvalidArgumentError: If either state_symb or label_symb isn't valid. Checked by q_inv and p_inv.
    """

    # Get the real state from the symbolic state
    x = q_inv(state_symb)
    x1, x2, x3 = x

    # Get the real action, disturbance from the symbolic state
    u , w = p_inv(label_symb)
    u1, u2 = u
    w1, w2, w3 = w

    x1_next = x1 + (u1 * math.cos(x3) + w1)
    x2_next = x2 + (u1 * math.sin(x3) + w2)
    x3_next = x3 + (u2 + w3) % (2 * math.pi)

    x_next = (x1_next, x2_next, x3_next)

    return q(x_next)

"""
Still gotta clear up the gap between each implementation:
    - Amina's automata,
    - Abdelmoughit's matrix,
    - and this...
 """