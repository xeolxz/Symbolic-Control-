"""Tests for baseline_v0.py, written with plain asserts.

Run from the part2 folder:  python tests/test_baseline_v0.py   or   python -m pytest tests/
N = 4 is only run if the environment variable BASELINE_SLOW=1 is set (about one minute).
The module works for one N at a time, so every test that changes N restores N = 3 at the end.
"""
import itertools
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import baseline_v0 as b


# ------------------------------------------------------------------------------------------
# States discretization (01_Abstraction, test1)
# ------------------------------------------------------------------------------------------
def test_states_discretization():
    assert b.N == 3
    # Partition
    partition = b.build_partition((b.Nx,) * b.N)
    assert partition.shape == (b.Nx ** b.N,)
    assert partition[0] == 0 and partition[-1] == b.Nx ** b.N - 1

    # Ids: room 0 is the most significant digit
    assert b.coordinate_to_symbolic_state((2, 0, 5)) == 205
    assert b.symbolic_state_to_coordinate(205) == (2, 0, 5)
    for symbolic_state in partition.tolist():          # exhaustive round trip for N = 3
        assert b.coordinate_to_symbolic_state(b.symbolic_state_to_coordinate(symbolic_state)) == symbolic_state

    # Abstraction interface: boundaries belong to the upper cell, x_max to the last cell
    assert b.abstraction_interface(np.array([17.0, 17.0, 17.0])) == 0
    assert b.abstraction_interface(np.array([17.5, 17.5, 17.5])) == 111
    assert b.abstraction_interface(np.array([22.0, 22.0, 22.0])) == 999
    assert b.abstraction_interface(np.array([16.99, 17.0, 17.0])) is None
    assert b.abstraction_interface(np.array([17.0, 22.01, 17.0])) is None

    # Cell bounds
    lower, upper = b.get_cell_bounds(205)
    assert lower.tolist() == [18.0, 17.0, 19.5] and upper.tolist() == [18.5, 17.5, 20.0]
    for symbolic_state in partition.tolist():
        lower, upper = b.get_cell_bounds(symbolic_state)
        np.testing.assert_allclose(upper - lower, 0.5)
        assert b.abstraction_interface(lower) == symbolic_state       # lower corner is in its own cell
    last_lower, last_upper = b.get_cell_bounds(999)
    assert last_upper.tolist() == [22.0, 22.0, 22.0]                  # cell 9 ends exactly at 22.0


# ------------------------------------------------------------------------------------------
# Commands discretization (01_Abstraction, test2)
# ------------------------------------------------------------------------------------------
def test_commands_discretization():
    commands = b.build_command_set((b.Nu,) * b.N)
    assert commands == list(range(27))
    # same order as itertools.product, room 0 most significant
    for symbolic_command, expected in zip(commands, itertools.product((0.0, 0.3, 0.6), repeat=3)):
        assert b.concretization_interface(symbolic_command).tolist() == list(expected)
    assert b.concretization_interface(0).tolist() == [0.0, 0.0, 0.0]
    assert b.concretization_interface(26).tolist() == [0.6, 0.6, 0.6]


# ------------------------------------------------------------------------------------------
# Dynamics and reachable box (01_Abstraction, test3)
# ------------------------------------------------------------------------------------------
def test_dynamics_and_reachable_states():
    y_lower, y_upper = b.reachable_states(0, 26)                      # cell (0,0,0), heaters 0.6
    np.testing.assert_allclose(y_lower, 17.972)
    np.testing.assert_allclose(y_upper, 18.4225)
    y_lower, _ = b.reachable_states(0, 0)                             # heaters off at 17
    np.testing.assert_allclose(y_lower, 16.19)
    y_lower, y_upper = b.reachable_states(b.coordinate_to_symbolic_state((4, 4, 4)), 0)
    np.testing.assert_allclose(y_lower, 18.1)
    np.testing.assert_allclose(y_upper, 18.5775)

    # D_x is circulant, non-negative (monotone system)
    Dx = b.D_x(np.array([0.0, 0.3, 0.6]))
    assert Dx.shape == (3, 3) and (Dx >= 0).all()
    assert Dx[0, 1] == b.alpha and Dx[0, 2] == b.alpha                # room 0 is the neighbour of room N-1

    # The Part 1 style box (centre -/+ D_x . half-width) equals the corner box [f(lower), f(upper)]
    rng = np.random.default_rng(1)
    try:
        for n in (3, 4, 5, 6):
            b.set_number_of_rooms(n)
            for _ in range(300):
                coordinate = tuple(int(k) for k in rng.integers(0, b.Nx, n))
                symbolic_state = b.coordinate_to_symbolic_state(coordinate)
                symbolic_command = int(rng.integers(0, b.Nu ** n))
                lower, upper = b.get_cell_bounds(symbolic_state)
                concrete_command = b.concretization_interface(symbolic_command)
                y_lower, y_upper = b.reachable_states(symbolic_state, symbolic_command)
                np.testing.assert_allclose(y_lower, b.system_dynamics(lower, concrete_command), atol=1e-12)
                np.testing.assert_allclose(y_upper, b.system_dynamics(upper, concrete_command), atol=1e-12)
    finally:
        b.set_number_of_rooms(3)


# ------------------------------------------------------------------------------------------
# Transition function (golden values of the specification, N = 3)
# ------------------------------------------------------------------------------------------
def test_transition_function():
    successors = b.transition_function(0, 26)
    assert successors == {b.coordinate_to_symbolic_state(c) for c in itertools.product((1, 2), repeat=3)}
    assert len(successors) == 8
    assert b.transition_function(0, 0) == set()                       # leaves X: empty set
    successors = b.transition_function(b.coordinate_to_symbolic_state((4, 4, 4)), 0)
    assert successors == {b.coordinate_to_symbolic_state(c) for c in itertools.product((2, 3), repeat=3)}

    # A box is narrower than a cell: at most two cells per room, hence at most 2**N successors
    for symbolic_state in range(b.Nx ** b.N):
        for symbolic_command in range(b.Nu ** b.N):
            successors = b.transition_function(symbolic_state, symbolic_command)
            if successors:
                coordinates = np.array([b.symbolic_state_to_coordinate(s) for s in successors])
                assert (coordinates.max(axis=0) - coordinates.min(axis=0) <= 1).all()


def test_soundness(samples=20000, seed=0):
    """Random real point in a random cell and a random command: whenever the abstraction says
    'safe', the true successor lies in [17, 22] and in a cell listed in g."""
    rng = np.random.default_rng(seed)
    violations = 0
    for _ in range(samples):
        symbolic_state = int(rng.integers(0, b.Nx ** b.N))
        symbolic_command = int(rng.integers(0, b.Nu ** b.N))
        successors = b.transition_function(symbolic_state, symbolic_command)
        if not successors:
            continue
        lower, upper = b.get_cell_bounds(symbolic_state)
        concrete_state = rng.uniform(lower, upper)
        next_state = b.system_dynamics(concrete_state, b.concretization_interface(symbolic_command))
        inside = not (np.any(next_state < b.x_min - b.eps) or np.any(next_state > b.x_max + b.eps))
        next_symbolic_state = b.abstraction_interface(np.clip(next_state, b.x_min, b.x_max))
        if not inside or next_symbolic_state not in successors:
            violations += 1
    assert violations == 0


# ------------------------------------------------------------------------------------------
# Safety algorithm and controller (04_Controller_Synthesis)
# ------------------------------------------------------------------------------------------
def room_has_good_command(left, own, right, u):
    """Independent oracle (the 'local' idea of Role D): does heater value u keep ONE room in
    [17, 22] when its left neighbour, itself and its right neighbour are in cells left, own, right?"""
    def next_temperature(t_left, t_own, t_right):
        return (t_own + b.alpha * (t_left + t_right - 2 * t_own) + b.beta * (b.Te - t_own)
                + b.gamma * (b.Th - t_own) * u)
    low = lambda cell: b.x_min + b.delta_x * cell
    return (next_temperature(low(left), low(own), low(right)) >= b.x_min - b.eps
            and next_temperature(low(left) + b.delta_x, low(own) + b.delta_x,
                                 low(right) + b.delta_x) <= b.x_max + b.eps)


def test_predecessor():
    everything = set(range(b.Nx ** b.N))
    assert b.predecessor(everything) == everything
    assert b.predecessor(set()) == set()
    # R = {cell 0 only}: no cell can force the system into it
    assert 0 not in b.predecessor({0})


def test_safety_and_controller_against_local_oracle():
    assert b.fill_transition_cache() == b.Nx ** b.N * b.Nu ** b.N     # 27000 entries for N = 3
    R, iterations = b.safety()
    assert len(R) == b.Nx ** b.N and iterations == 1                  # golden: all cells, 1 iteration

    for symbolic_state in range(b.Nx ** b.N):
        coordinate = b.symbolic_state_to_coordinate(symbolic_state)
        valid_commands = b.controller(symbolic_state, R)
        assert valid_commands                                         # every cell has a safe command
        for symbolic_command in range(b.Nu ** b.N):
            u = b.concretization_interface(symbolic_command)
            every_room_ok = all(
                room_has_good_command(coordinate[room - 1], coordinate[room],
                                      coordinate[(room + 1) % b.N], u[room])
                for room in range(b.N))
            assert (symbolic_command in valid_commands) == every_room_ok

    assert 0 not in b.controller(0, R) and 26 in b.controller(0, R)   # heaters off at 17 is unsafe
    assert b.controller(0, set()) == set()                            # outside the winning set: nothing


def test_simulate():
    R, _ = b.safety()
    rng = np.random.default_rng(0)
    for seed in range(3):
        random.seed(seed)
        lower, upper = b.get_cell_bounds(int(rng.choice(sorted(R))))
        trajectory = b.simulate(rng.uniform(lower, upper), R, max_steps=3000)
        assert len(trajectory) == 3001                                # never stopped early
        states = np.array(trajectory)
        assert states.min() >= b.x_min and states.max() <= b.x_max


def test_cache_is_clearable():
    b.fill_transition_cache()
    assert b.transition_function.cache_info().currsize > 0
    b.set_number_of_rooms(3)
    assert b.transition_function.cache_info().currsize == 0


def test_N4_slow():
    if os.environ.get("BASELINE_SLOW") != "1":
        return
    try:
        b.set_number_of_rooms(4)
        assert b.fill_transition_cache() == 10 ** 4 * 3 ** 4
        R, iterations = b.safety()
        assert len(R) == 10 ** 4 and iterations == 1
    finally:
        b.set_number_of_rooms(3)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("ok ", name)
    print("all baseline_v0 tests passed")
