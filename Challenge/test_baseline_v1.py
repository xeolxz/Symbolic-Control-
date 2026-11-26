"""Tests for baseline_v1.py, written with plain asserts.

Run from the part2 folder:  python tests/test_baseline_v1.py   or   python -m pytest tests/
N = 4 is only run if the environment variable BASELINE_SLOW=1 is set.
The module works for one N at a time, so every test that changes N restores N = 3 at the end.

v1 differs from v0 only in ``reachable_states``: it evaluates the dynamics at the lower and upper
corner of the cell instead of ``f(centre) -/+ D_x . half_width`` (``D_x`` no longer exists). So besides
repeating the golden values of v0, this file checks that
    * the corner shortcut is justified (the dynamics are monotone, and the box equals the min / max
      over ALL 2**N corners), and
    * v1 returns exactly the same boxes, transitions, safe set and controller as v0.
"""
import itertools
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import baseline_v0 as v0
import baseline_v1 as b


def set_rooms(n):
    """Set N in both modules (the comparison tests need them in sync)."""
    b.set_number_of_rooms(n)
    v0.set_number_of_rooms(n)


# ------------------------------------------------------------------------------------------
# States discretization
# ------------------------------------------------------------------------------------------
def test_states_discretization():
    assert b.N == 3
    partition = b.build_partition((b.Nx,) * b.N)
    assert partition.shape == (b.Nx ** b.N,)
    assert partition[0] == 0 and partition[-1] == b.Nx ** b.N - 1

    # Ids: room 0 is the most significant digit
    assert b.coordinate_to_symbolic_state((2, 0, 5)) == 205
    assert b.symbolic_state_to_coordinate(205) == (2, 0, 5)
    for symbolic_state in partition.tolist():
        assert b.coordinate_to_symbolic_state(b.symbolic_state_to_coordinate(symbolic_state)) == symbolic_state

    # Boundaries belong to the upper cell, x_max to the last cell
    assert b.abstraction_interface(np.array([17.0, 17.0, 17.0])) == 0
    assert b.abstraction_interface(np.array([17.5, 17.5, 17.5])) == 111
    assert b.abstraction_interface(np.array([22.0, 22.0, 22.0])) == 999
    assert b.abstraction_interface(np.array([16.99, 17.0, 17.0])) is None
    assert b.abstraction_interface(np.array([17.0, 22.01, 17.0])) is None

    lower, upper = b.get_cell_bounds(205)
    assert lower.tolist() == [18.0, 17.0, 19.5] and upper.tolist() == [18.5, 17.5, 20.0]
    for symbolic_state in partition.tolist():
        lower, upper = b.get_cell_bounds(symbolic_state)
        np.testing.assert_allclose(upper - lower, 0.5)
        assert b.abstraction_interface(lower) == symbolic_state
    last_lower, last_upper = b.get_cell_bounds(999)
    assert last_upper.tolist() == [22.0, 22.0, 22.0]


# ------------------------------------------------------------------------------------------
# Commands discretization
# ------------------------------------------------------------------------------------------
def test_commands_discretization():
    commands = b.build_command_set((b.Nu,) * b.N)
    assert commands == list(range(27))
    for symbolic_command, expected in zip(commands, itertools.product((0.0, 0.3, 0.6), repeat=3)):
        assert b.concretization_interface(symbolic_command).tolist() == list(expected)
    assert b.concretization_interface(0).tolist() == [0.0, 0.0, 0.0]
    assert b.concretization_interface(26).tolist() == [0.6, 0.6, 0.6]


# ------------------------------------------------------------------------------------------
# Dynamics and reachable box
# ------------------------------------------------------------------------------------------
def test_reachable_states_golden_values():
    y_lower, y_upper = b.reachable_states(0, 26)                      # cell (0,0,0), heaters 0.6
    np.testing.assert_allclose(y_lower, 17.972)
    np.testing.assert_allclose(y_upper, 18.4225)
    y_lower, _ = b.reachable_states(0, 0)                             # heaters off at 17
    np.testing.assert_allclose(y_lower, 16.19)
    y_lower, y_upper = b.reachable_states(b.coordinate_to_symbolic_state((4, 4, 4)), 0)
    np.testing.assert_allclose(y_lower, 18.1)
    np.testing.assert_allclose(y_upper, 18.5775)
    assert not hasattr(b, "D_x")                                      # v1 does not build the matrix


def test_system_is_monotone():
    """The justification of the corner shortcut: every partial derivative of the dynamics is >= 0
    for every admissible heater value, so min / max of f over a cell sit at its lower / upper corner."""
    for u in (b.u_min, b.u_min + b.delta_u, b.u_max):
        assert 1 - 2 * b.alpha - b.beta - b.gamma * u >= 0.001 - 1e-12   # d T_i' / d T_i
    assert b.alpha > 0                                                   # d T_i' / d T_{i+-1}

    # Numerical check: raising any single room never lowers any next temperature
    rng = np.random.default_rng(2)
    for n in (3, 4, 5):
        try:
            b.set_number_of_rooms(n)
            for _ in range(200):
                x = rng.uniform(b.x_min, b.x_max, n)
                u = b.concretization_interface(int(rng.integers(0, b.Nu ** n)))
                base = b.system_dynamics(x, u)
                for room in range(n):
                    bumped = x.copy()
                    bumped[room] += 0.01
                    assert (b.system_dynamics(bumped, u) >= base - 1e-12).all()
        finally:
            b.set_number_of_rooms(3)


def test_reachable_box_equals_extremes_over_all_corners():
    """Independent oracle: the box is the componentwise min / max of f over all 2**N cell corners."""
    rng = np.random.default_rng(1)
    for n in (3, 4, 5):
        try:
            b.set_number_of_rooms(n)
            for _ in range(150):
                symbolic_state = int(rng.integers(0, b.Nx ** n))
                symbolic_command = int(rng.integers(0, b.Nu ** n))
                lower, upper = b.get_cell_bounds(symbolic_state)
                u = b.concretization_interface(symbolic_command)
                images = np.array([b.system_dynamics(np.where(mask, upper, lower), u)
                                   for mask in itertools.product((False, True), repeat=n)])
                y_lower, y_upper = b.reachable_states(symbolic_state, symbolic_command)
                np.testing.assert_allclose(y_lower, images.min(axis=0), atol=1e-12)
                np.testing.assert_allclose(y_upper, images.max(axis=0), atol=1e-12)
        finally:
            b.set_number_of_rooms(3)


# ------------------------------------------------------------------------------------------
# Transition function
# ------------------------------------------------------------------------------------------
def test_transition_function():
    successors = b.transition_function(0, 26)
    assert successors == {b.coordinate_to_symbolic_state(c) for c in itertools.product((1, 2), repeat=3)}
    assert len(successors) == 8
    assert b.transition_function(0, 0) == set()                       # leaves X: empty set
    successors = b.transition_function(b.coordinate_to_symbolic_state((4, 4, 4)), 0)
    assert successors == {b.coordinate_to_symbolic_state(c) for c in itertools.product((2, 3), repeat=3)}

    for symbolic_state in range(b.Nx ** b.N):
        for symbolic_command in range(b.Nu ** b.N):
            successors = b.transition_function(symbolic_state, symbolic_command)
            if successors:
                coordinates = np.array([b.symbolic_state_to_coordinate(s) for s in successors])
                assert (coordinates.max(axis=0) - coordinates.min(axis=0) <= 1).all()


def test_soundness(samples=20000, seed=0):
    """Whenever the abstraction says 'safe', the true successor lies in [17, 22] and in a listed cell."""
    rng = np.random.default_rng(seed)
    violations = 0
    for _ in range(samples):
        symbolic_state = int(rng.integers(0, b.Nx ** b.N))
        symbolic_command = int(rng.integers(0, b.Nu ** b.N))
        successors = b.transition_function(symbolic_state, symbolic_command)
        if not successors:
            continue
        lower, upper = b.get_cell_bounds(symbolic_state)
        next_state = b.system_dynamics(rng.uniform(lower, upper), b.concretization_interface(symbolic_command))
        inside = not (np.any(next_state < b.x_min - b.eps) or np.any(next_state > b.x_max + b.eps))
        next_symbolic_state = b.abstraction_interface(np.clip(next_state, b.x_min, b.x_max))
        if not inside or next_symbolic_state not in successors:
            violations += 1
    assert violations == 0


# ------------------------------------------------------------------------------------------
# v1 must agree with v0
# ------------------------------------------------------------------------------------------
def test_same_boxes_as_v0():
    rng = np.random.default_rng(3)
    try:
        for n in (3, 4, 5, 6):
            set_rooms(n)
            for _ in range(300):
                symbolic_state = int(rng.integers(0, b.Nx ** n))
                symbolic_command = int(rng.integers(0, b.Nu ** n))
                new_lower, new_upper = b.reachable_states(symbolic_state, symbolic_command)
                old_lower, old_upper = v0.reachable_states(symbolic_state, symbolic_command)
                np.testing.assert_allclose(new_lower, old_lower, atol=1e-12)
                np.testing.assert_allclose(new_upper, old_upper, atol=1e-12)
    finally:
        set_rooms(3)


def test_same_abstraction_as_v0():
    """Every (state, command) pair of N = 3. The eps-rounding makes boxes lying exactly on a cell
    boundary sensitive to 1e-15 differences, so equality of the sets is the check that matters."""
    set_rooms(3)
    different = [(s, a) for s in range(b.Nx ** 3) for a in range(b.Nu ** 3)
                 if b.transition_function(s, a) != v0.transition_function(s, a)]
    assert different == []


def test_same_safe_set_and_controller_as_v0():
    set_rooms(3)
    R, iterations = b.safety()
    R0, iterations0 = v0.safety()
    assert R == R0 and iterations == iterations0
    for symbolic_state in range(0, b.Nx ** 3, 7):
        assert b.controller(symbolic_state, R) == v0.controller(symbolic_state, R0)


# ------------------------------------------------------------------------------------------
# Safety algorithm and controller
# ------------------------------------------------------------------------------------------
def room_has_good_command(left, own, right, u):
    """Independent oracle (the 'local' idea): does heater value u keep ONE room in [17, 22]
    when its neighbours and itself are in cells left, own, right?"""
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
    assert 0 not in b.predecessor({0})


def test_safety_and_controller_against_local_oracle():
    assert b.fill_transition_cache() == b.Nx ** b.N * b.Nu ** b.N     # 27000 entries for N = 3
    R, iterations = b.safety()
    assert len(R) == b.Nx ** b.N and iterations == 1

    for symbolic_state in range(b.Nx ** b.N):
        coordinate = b.symbolic_state_to_coordinate(symbolic_state)
        valid_commands = b.controller(symbolic_state, R)
        assert valid_commands
        for symbolic_command in range(b.Nu ** b.N):
            u = b.concretization_interface(symbolic_command)
            every_room_ok = all(
                room_has_good_command(coordinate[room - 1], coordinate[room],
                                      coordinate[(room + 1) % b.N], u[room])
                for room in range(b.N))
            assert (symbolic_command in valid_commands) == every_room_ok

    assert 0 not in b.controller(0, R) and 26 in b.controller(0, R)
    assert b.controller(0, set()) == set()


def test_simulate():
    R, _ = b.safety()
    rng = np.random.default_rng(0)
    for seed in range(3):
        random.seed(seed)
        lower, upper = b.get_cell_bounds(int(rng.choice(sorted(R))))
        trajectory = b.simulate(rng.uniform(lower, upper), R, max_steps=3000)
        assert len(trajectory) == 3001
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
    print("all baseline_v1 tests passed")
