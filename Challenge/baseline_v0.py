"""Baseline v0: the Part 1 unicycle pipeline (01_Abstraction + 04_Controller_Synthesis)
ported to the circular N-room building.

This module is the *explicit, pure-Python* method: the abstraction is a table
``g(symbolic_state, symbolic_command) -> set of symbolic states`` filled lazily and memoised, and the
safety fixed point loops over every (state, command) pair. It is correct but does not scale; its
benchmark is the "before" picture that the later optimisations are compared against.

Vocabulary (same as in the Part 1 notebooks)
    concrete state     np.ndarray of shape (N,): the N room temperatures.
    symbolic state     one integer identifying a cell of the partition (a box of side 0.5 in every room).
    coordinate         tuple of N integers in 0..Nx-1: the cell index of every room.
    concrete command   np.ndarray of shape (N,): one heater value per room, each in {0.0, 0.3, 0.6}.
    symbolic command   one integer identifying a concrete command.
    g(s, a)            set of symbolic states the system may reach from cell s under command a.
                       An EMPTY set means "the reachable box leaves [x_min, x_max]": unsafe.

Conventions (SPECIFICATIONS, section 2)
    * Symbolic state id: room 0 is the MOST significant digit, base Nx = 10.
      N = 3: coordinate (2, 0, 5) <-> id 205.   (Part 1 used the opposite order: i + j*Nx1 + ...)
    * Symbolic command id: room 0 is the MOST significant digit, base Nu = 3.
      N = 3: (0, 0, 0) -> 0 and (0.6, 0.6, 0.6) -> 26.
    * A temperature exactly on a cell boundary belongs to the UPPER cell; x_max belongs to the last cell.
    * ``eps`` is the numerical tolerance used by every rounding / comparison.

Where each function comes from
    01_Abstraction   build_partition, coordinate_to_symbolic_state, abstraction_interface,
                     symbolic_state_to_coordinate, get_cell_bounds, build_command_set,
                     concretization_interface, system_dynamics, get_center_x, get_half_width_x,
                     D_x, reachable_states, transition_function.
    04_Controller    predecessor, reachability -> safety, controller.
    05_Simulations   simulate (reduced to a closed-loop check; there is no mission to complete).
    Removed          get_center_w, get_half_width_w, D_w (no disturbance), non_disjoint_state and the
                     modulo-2*pi of the heading (no angle), 02 and 03 (labels, automaton, product),
                     controller_layered and layer_of (they belong to reachability).
    Added            set_number_of_rooms and fill_transition_cache (end of the file), needed to
                     change N and to time the abstraction separately from the fixed point.

Quick use::

    python baseline_v0.py 3          # N = 3: fills the abstraction, runs safety, prints a summary
    python -m doctest baseline_v0.py # runs the examples written in the docstrings (N = 3)
"""
import functools
import itertools
import math
import random

import numpy as np

# ==========================================================================================
# Defining problem's constants
# ==========================================================================================
# Number of rooms, N >= 3. Do not assign it directly after import: use set_number_of_rooms(n),
# otherwise the memoised abstraction still holds results computed for the previous N.
N = 3
# Temperature bounds of every room; they are also the bounds of the state space X.
x_min = 17.0
x_max = 22.0
# Heater bounds (u_i in {0.0, 0.3, 0.6}).
u_min = 0.0
u_max = 0.6
# Number of intervals per room (cells) and number of heater values per room.
Nx = 10
Nu = 3
# Heat-exchange coefficient between neighbouring rooms, loss to outside, heater gain.
alpha = 0.45
beta = 0.045
gamma = 0.09
# Outside temperature and heater temperature.
Te = -1.0
Th = 50.0
# Numerical tolerance, the same everywhere (SPECIFICATIONS, section 2).
eps = 1e-9

# ------------------------------------------------------------------------------------------
# Determining step sizes
# ------------------------------------------------------------------------------------------
delta_x = (x_max - x_min) / Nx          # cell width: 0.5
delta_u = (u_max - u_min) / (Nu - 1)    # spacing between heater values: 0.3


# ==========================================================================================
# Discretizing the states X
# ==========================================================================================
def build_partition(subdivisions: tuple[int, ...]) -> np.ndarray:
    """Build the 1D array of all symbolic-state identifiers.

    Args:
        subdivisions: number of cells of each room, e.g. ``(Nx,) * N``.

    Returns:
        ``np.arange(prod(subdivisions))``. Never call it for N >= 8 (10**8 ids is 800 MB).

    Example:
        >>> build_partition((Nx,) * N).shape
        (1000,)
    """
    total_states = math.prod(subdivisions)
    return np.arange(total_states)


def coordinate_to_symbolic_state(coordinate: tuple[int, ...]) -> int:
    """Convert a coordinate (one cell index per room) into its symbolic-state id.

    Room 0 is the most significant digit, base ``Nx``.

    Args:
        coordinate: N integers in ``0..Nx-1``.

    Returns:
        The symbolic-state id.

    Example:
        >>> coordinate_to_symbolic_state((2, 0, 5))
        205
    """
    symbolic_state = 0
    for index in coordinate:
        symbolic_state = symbolic_state * Nx + int(index)
    return symbolic_state


def abstraction_interface(concrete_state: np.ndarray) -> int | None:
    """Map a concrete state to the id of the symbolic cell containing it (the map q: X -> Xi).

    A temperature on a cell boundary belongs to the upper cell, and ``x_max`` belongs to the last cell.

    Args:
        concrete_state: temperatures of the N rooms, shape (N,).

    Returns:
        The symbolic-state id, or ``None`` if any room is outside ``[x_min, x_max]``.

    Example:
        >>> abstraction_interface(np.array([17.5, 17.5, 17.5]))
        111
        >>> abstraction_interface(np.array([22.0, 22.0, 22.0]))
        999
        >>> abstraction_interface(np.array([16.99, 17.0, 17.0])) is None
        True
    """
    if np.any(concrete_state < x_min) or np.any(concrete_state > x_max):
        return None
    coordinate = tuple(min(math.floor((temperature - x_min) / delta_x), Nx - 1)
                       for temperature in concrete_state)
    return coordinate_to_symbolic_state(coordinate)


def symbolic_state_to_coordinate(symbolic_state: int) -> tuple[int, ...]:
    """Inverse of ``coordinate_to_symbolic_state``.

    Args:
        symbolic_state: a symbolic-state id in ``0..Nx**N - 1``.

    Returns:
        Tuple of N cell indices, room 0 first.

    Example:
        >>> symbolic_state_to_coordinate(205)
        (2, 0, 5)
    """
    symbolic_state = int(symbolic_state)
    coordinate = [0] * N
    for room in range(N - 1, -1, -1):
        symbolic_state, coordinate[room] = divmod(symbolic_state, Nx)
    return tuple(coordinate)


def get_cell_bounds(symbolic_state: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the lower and upper bounds of a cell, one value per room.

    Args:
        symbolic_state: a symbolic-state id.

    Returns:
        ``(lower, upper)``, two arrays of shape (N,) with ``upper - lower == delta_x`` everywhere.

    Example:
        >>> lower, upper = get_cell_bounds(205)
        >>> lower.tolist(), upper.tolist()
        ([18.0, 17.0, 19.5], [18.5, 17.5, 20.0])
    """
    coordinate = np.array(symbolic_state_to_coordinate(symbolic_state))
    lower = x_min + coordinate * delta_x
    upper = lower + delta_x
    return lower, upper


# ==========================================================================================
# Discretizing the commands U
# ==========================================================================================
def build_command_set(subdivisions: tuple[int, ...]) -> list[int]:
    """Build the finite set of symbolic commands.

    Args:
        subdivisions: number of heater values of each room, e.g. ``(Nu,) * N``.

    Returns:
        The list ``[0, 1, ..., prod(subdivisions) - 1]`` (3**N ids).

    Example:
        >>> len(build_command_set((Nu,) * N))
        27
    """
    return [i for i in range(0, math.prod(subdivisions))]


def concretization_interface(symbolic_command: int) -> np.ndarray:
    """Map a symbolic command to its concrete command (the map p: Sigma -> U).

    Room 0 is the most significant base-3 digit, so the order is that of
    ``itertools.product((0.0, 0.3, 0.6), repeat=N)``.

    Args:
        symbolic_command: a command id in ``0..Nu**N - 1``.

    Returns:
        The N heater values, shape (N,).

    Example:
        >>> concretization_interface(0).tolist()
        [0.0, 0.0, 0.0]
        >>> concretization_interface(26).tolist()
        [0.6, 0.6, 0.6]
    """
    symbolic_command = int(symbolic_command)
    concrete_command = np.zeros(N)
    for room in range(N - 1, -1, -1):
        symbolic_command, digit = divmod(symbolic_command, Nu)
        concrete_command[room] = u_min + delta_u * digit
    return concrete_command


# ==========================================================================================
# Approximating the system dynamics
# ==========================================================================================
def system_dynamics(concrete_state: np.ndarray, concrete_command: np.ndarray) -> np.ndarray:
    """Next concrete state of the circular building (room 0 is the neighbour of room N-1).

    ``T_i' = T_i + alpha*(T_{i+1} + T_{i-1} - 2*T_i) + beta*(Te - T_i) + gamma*(Th - T_i)*u_i``

    Compared with Part 1 the ``perturbation`` argument is gone (no disturbance).

    Args:
        concrete_state: temperatures, shape (N,).
        concrete_command: heater values, shape (N,).

    Returns:
        Next temperatures, shape (N,).

    Example:
        >>> system_dynamics(np.full(N, 17.0), np.full(N, 0.6)).tolist()  # doctest: +ELLIPSIS
        [17.972..., 17.972..., 17.972...]
    """
    return (concrete_state
            + alpha * (np.roll(concrete_state, -1) + np.roll(concrete_state, 1) - 2 * concrete_state)
            + beta * (Te - concrete_state)
            + gamma * (Th - concrete_state) * concrete_command)


def get_center_x(symbolic_state: int) -> np.ndarray:
    """Centre of a cell, shape (N,)."""
    lower, upper = get_cell_bounds(symbolic_state)
    return (lower + upper) / 2


def get_half_width_x(symbolic_state: int) -> np.ndarray:
    """Half-width of a cell in every room, shape (N,) (always ``delta_x / 2 = 0.25``)."""
    lower, upper = get_cell_bounds(symbolic_state)
    return (-lower + upper) / 2


def D_x(command: np.ndarray) -> np.ndarray:
    """Derivative-bound matrix: entry (i, j) bounds ``|d f_i / d T_j|``.

    It is circulant: the diagonal is ``|1 - 2*alpha - beta - gamma*u_i|`` and the two neighbours
    of room i have ``alpha``. Every entry is >= 0 (the system is *monotone*), so the box built with
    it is exactly the box ``[f(lower corner), f(upper corner)]`` of the specification.
    Compared with Part 1 it is N x N instead of 3 x 3, and ``D_w`` no longer exists.

    Args:
        command: concrete command, shape (N,).

    Returns:
        Matrix of shape (N, N).

    Example:
        >>> D_x(np.zeros(N)).round(3).tolist()
        [[0.055, 0.45, 0.45], [0.45, 0.055, 0.45], [0.45, 0.45, 0.055]]
    """
    matrix = np.zeros((N, N))
    for room in range(N):
        matrix[room, room] = abs(1 - 2 * alpha - beta - gamma * command[room])
        matrix[room, (room + 1) % N] += alpha
        matrix[room, (room - 1) % N] += alpha
    return matrix


# ==========================================================================================
# Computing the set Y_{zeta, sigma}
# ==========================================================================================
def reachable_states(symbolic_state: int, symbolic_command: int) -> tuple[np.ndarray, np.ndarray]:
    """Box ``(y_lower, y_upper)`` containing every successor of a cell under a command.

    ``y = f(centre) -/+ D_x(command) @ half_width``. Because the dynamics are linear and monotone,
    the box is exact: it is the smallest box containing the image of the cell.

    Args:
        symbolic_state: a symbolic-state id.
        symbolic_command: a symbolic-command id.

    Returns:
        ``(y_lower, y_upper)``, two arrays of shape (N,). They can lie outside ``[x_min, x_max]``.

    Example:
        >>> y_lower, y_upper = reachable_states(0, 26)   # cell (0,0,0), heaters at 0.6
        >>> y_lower.round(4).tolist(), y_upper.round(4).tolist()
        ([17.972, 17.972, 17.972], [18.4225, 18.4225, 18.4225])
    """
    center_x = get_center_x(symbolic_state)
    concrete_command = concretization_interface(symbolic_command)
    Dx = D_x(concrete_command)
    vector_x = get_half_width_x(symbolic_state)
    y_lower = system_dynamics(center_x, concrete_command) - Dx @ vector_x
    y_upper = system_dynamics(center_x, concrete_command) + Dx @ vector_x
    return y_lower, y_upper


# ==========================================================================================
# Determining the transition function g(zeta, sigma)
# ==========================================================================================
@functools.lru_cache(maxsize=None) 
def transition_function(symbolic_state: int, symbolic_command: int) -> set[int]:
    """Return all symbolic states intersecting the reachable box (the abstraction g).

    The result is memoised and the cache never evicts (Part 1 used ``maxsize = states * commands``;
    ``None`` is the same without recomputing it for each N). **The returned set is shared with the
    cache: do not modify it.** The cache is the abstraction's memory footprint.

    Rounding is the conservative rule of the specification: a box edge lying within ``eps`` of a cell
    boundary also includes the neighbouring cell, and the box is clipped to cells ``0..Nx-1``.

    Args:
        symbolic_state: a symbolic-state id.
        symbolic_command: a symbolic-command id.

    Returns:
        The set of successor ids (at most 2**N: the box is narrower than a cell, so at most two
        cells per room), or the EMPTY set if the box leaves ``[x_min, x_max]`` in any room.

    Example:
        >>> sorted(transition_function(0, 26))     # cell (0,0,0), heaters at 0.6
        [111, 112, 121, 122, 211, 212, 221, 222]
        >>> transition_function(0, 0)              # heaters off at 17 degrees: reaches 16.19
        set()
    """
    # Take the lower and upper bounds of Y_{zeta, sigma}
    y_lower, y_upper = reachable_states(symbolic_state, symbolic_command)

    # Unsafe transition: the box leaves X in some room (up to the tolerance eps).
    if np.any(y_lower < x_min - eps) or np.any(y_upper > x_max + eps):
        return set()

    # Coordinate of the first and of the last cell touched by the box, in every room.
    coordinate_lower = np.clip(np.floor((y_lower - x_min) / delta_x - eps), 0, Nx - 1).astype(int)
    coordinate_upper = np.clip(np.floor((y_upper - x_min) / delta_x + eps), 0, Nx - 1).astype(int)

    # Produces every combination with one cell per room, that cell being a reachable state (at most 2^N successors)
    successors = set()
    for coordinate in itertools.product(
        *(
            range(lower, upper + 1) for lower, upper in zip(coordinate_lower, coordinate_upper)
        )
    ):
        successors.add(coordinate_to_symbolic_state(coordinate))

    return successors


# ==========================================================================================
# Predecessor operator Pre(R)
# ==========================================================================================
def predecessor(R: set[int]) -> set[int]:
    """Pre(R) = { zeta in Xi | exists sigma, empty != g(zeta, sigma) subset of R }.

    A state is a predecessor of R if some command has a NON-empty successor set entirely inside R.
    The non-emptiness requirement is what makes a command that leaves X unsafe.

    Args:
        R: a set of symbolic-state ids.

    Returns:
        The set of symbolic states that can be forced to stay in R for one step.

    Example:
        >>> len(predecessor(set(build_partition((Nx,) * N).tolist())))   # R = all cells
        1000
        >>> predecessor(set())                                           # nothing is inside the empty set
        set()
    """
    predecessors = set()
    commands = build_command_set((Nu,) * N)     # built once; Part 1 rebuilt it inside the loop

    for symbolic_state in build_partition((Nx,) * N).tolist():
        for command in commands:
            successors = transition_function(symbolic_state, command)
            if successors and successors.issubset(R):
                predecessors.add(symbolic_state)
                break

    return predecessors


# ==========================================================================================
# Implementing the safety algorithm   (replaces `reachability`, Algorithm 2)
# ==========================================================================================
def safety(verbose: bool = False) -> tuple[set[int], int]:
    """Largest set of cells from which the system can stay in X forever (Algorithm 1).

    ``R_0 = all cells`` and ``R_{k+1} = R_k  intersect  Pre(R_k)``, stopped when ``R_{k+1} == R_k``.
    ``R`` only shrinks. Same loop shape as ``reachability`` in Part 1, but starting from all cells
    and intersecting instead of starting from a target and taking a union.

    Args:
        verbose: print, for every iteration, how many states were removed and how many remain.

    Returns:
        ``(R, iterations)``: the safe set (controllable cells) and the number of times ``predecessor``
        was applied, *including* the last application that confirmed the fixed point. So
        "fixed point after 1 iteration" (the golden value for N = 3, 4, 5) means ``iterations == 1``.
    """
    current_accumulator = set(build_partition((Nx,) * N).tolist())

    if verbose:
        print("Started safety ...")

    iteration = 0
    while True:
        new_accumulator = current_accumulator & predecessor(current_accumulator)

        removed_states = current_accumulator - new_accumulator

        if verbose:
            print(
                f"Iteration {iteration}: "
                f"{len(removed_states)} removed states, "
                f"{len(new_accumulator)} total states"
            )

        iteration += 1
        if new_accumulator == current_accumulator:
            break

        current_accumulator = new_accumulator

    return current_accumulator, iteration


# ==========================================================================================
# Constructing the controller
# ==========================================================================================
def controller(symbolic_state: int, winning_set: set[int]) -> set[int]:
    """Commands that keep the system inside ``winning_set`` for one more step.

    Here ``winning_set`` is the safe set R returned by ``safety`` (the name is kept from Part 1,
    where it was the winning set of the reachability game). It must be the FINAL R, not an
    intermediate iterate.

    Args:
        symbolic_state: a symbolic-state id.
        winning_set: the safe set R.

    Returns:
        The ids of all commands whose successor set is non-empty and inside ``winning_set``.
        Empty if ``symbolic_state`` is not in ``winning_set``.

    Example:
        >>> R, _ = safety()
        >>> 0 in controller(0, R), 26 in controller(0, R)   # cell (0,0,0): heaters off is unsafe
        (False, True)
    """
    if symbolic_state not in winning_set:
        return set()

    valid_commands = set()

    for command in build_command_set((Nu,) * N):
        successors = transition_function(symbolic_state, command)

        if successors and successors.issubset(winning_set):
            valid_commands.add(command)

    return valid_commands


# ==========================================================================================
# Simulating the controller   (replaces 05: no mission, only "never leave X")
# ==========================================================================================
def simulate(concrete_state: np.ndarray, winning_set: set[int], max_steps: int = 1000) -> list[np.ndarray]:
    """Closed-loop run: at each step apply a random allowed command and update the temperatures.

    Part 1 returned an empty list on failure; here staying inside X forever is the whole
    specification, so the visited states are always returned and the caller checks them.
    The run stops early if the state leaves X, leaves ``winning_set``, or no command is allowed;
    in the first case the last state of the trajectory is the offending one. A run that survives
    returns ``max_steps + 1`` states. Use ``random.seed`` for reproducible runs.

    Args:
        concrete_state: initial temperatures, shape (N,).
        winning_set: the safe set R.
        max_steps: number of steps to simulate.

    Returns:
        List of concrete states, the initial one included.
    """
    concrete_state = np.asarray(concrete_state, dtype=float)
    trajectory = [concrete_state]

    for _ in range(max_steps):
        # Abstraction
        symbolic_state = abstraction_interface(concrete_state)
        if symbolic_state is None or symbolic_state not in winning_set:
            return trajectory

        # Controller
        valid_commands = controller(symbolic_state, winning_set)
        if not valid_commands:
            return trajectory
        symbolic_command = random.choice(sorted(valid_commands))

        # Concretize the command and apply the dynamics
        concrete_command = concretization_interface(symbolic_command)
        concrete_state = system_dynamics(concrete_state, concrete_command)
        trajectory.append(concrete_state)

    return trajectory


# ==========================================================================================
# ADDED FOR THE BENCHMARK (not in the Part 1 notebooks)
# ==========================================================================================
def set_number_of_rooms(n: int) -> None:
    """Change N and empty the memoised abstraction (it was computed for the previous N).

    Use this instead of assigning ``N`` directly. Only ``N`` changes: every other constant is
    independent of it.

    Args:
        n: new number of rooms, ``n >= 3``.
    """
    global N
    if n < 3:
        raise ValueError("the building needs N >= 3 rooms")
    N = n
    transition_function.cache_clear()


def fill_transition_cache() -> int:
    """Compute and memoise ``transition_function`` for every (state, command) pair.

    ``transition_function`` is lazy: without this call the abstraction is built inside the first
    ``predecessor`` pass, so building it and running the fixed point cannot be timed separately.
    After it, ``safety`` only reads the cache. To start a repeated measurement from scratch call
    ``transition_function.cache_clear()`` (or ``set_number_of_rooms``).

    Returns:
        The number of cached entries, i.e. ``Nx**N * Nu**N``.
    """
    symbolic_commands = build_command_set((Nu,) * N)

    for symbolic_state in build_partition((Nx,) * N).tolist():
        for symbolic_command in symbolic_commands:
            transition_function(symbolic_state, symbolic_command)
    return transition_function.cache_info().currsize


if __name__ == "__main__":
    import sys, time

    if len(sys.argv) > 1:
        set_number_of_rooms(int(sys.argv[1]))

    print("Filling transition cache with", (Nx * Nu) ** N, "(state, command) pairs excluding successors...")
    start = time.time()
    entries = fill_transition_cache()
    end = time.time()

    print("fill_transition_cache -> Took:", round(end - start, 5), "seconds")

    start = time.time()
    R, iterations = safety(verbose=True)
    end = time.time()

    print("safety -> Took:", round(end - start, 5), "seconds")

    print(f"N={N}: {Nx ** N} states, {Nu ** N} commands, {entries} cached entries, "
          f"|R|={len(R)} ({100 * len(R) / Nx ** N:.1f}%), iterations={iterations}")
