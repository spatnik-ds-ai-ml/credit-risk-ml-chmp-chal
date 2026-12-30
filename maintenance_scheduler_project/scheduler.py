"""Small, synthetic aircraft maintenance scheduling MILP demo.

Run: python scheduler.py
Requires: scipy>=1.11, numpy>=1.24
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint


@dataclass(frozen=True)
class Task:
    name: str
    aircraft: str
    duration: int
    mechanics: int
    earliest: int
    latest_finish: int
    preferred_start: int


TASKS = (
    Task('A320 inspection', 'AC01', 2, 2, 0, 6, 0),
    Task('A320 avionics', 'AC01', 1, 1, 2, 8, 3),
    Task('B737 inspection', 'AC02', 2, 2, 0, 7, 1),
    Task('B737 hydraulic', 'AC02', 1, 2, 2, 8, 4),
    Task('A321 checks', 'AC03', 2, 1, 0, 8, 2),
)


def solve(tasks=TASKS, horizon=8, mechanic_capacity=3):
    """Minimize deviations from preferred starts, respecting time and resources.

    Binary x[i,s] = 1 if task i begins at integer slot s.
    Constraints: exactly one start per task; mechanic use <= capacity per
    slot; at most one task per aircraft in each slot. No precedence modelled.
    """
    if horizon <= 0 or mechanic_capacity <= 0:
        raise ValueError('horizon and mechanic_capacity must be positive')
    if not tasks:
        return {}, 0.0
    options = [(i, s) for i, t in enumerate(tasks)
               for s in range(t.earliest, t.latest_finish - t.duration + 1)
               if s >= 0 and s + t.duration <= horizon]
    if any(not any(i == j for j, _ in options) for i in range(len(tasks))):
        raise ValueError('At least one task has no feasible start window')
    n = len(options)
    rows, lower, upper = [], [], []
    def add(indices, coefficients, lo, hi):
        row = np.zeros(n)
        for j, coefficient in zip(indices, coefficients):
            row[j] = coefficient
        rows.append(row); lower.append(lo); upper.append(hi)
    for i in range(len(tasks)):
        indices = [j for j, (k, _) in enumerate(options) if k == i]
        add(indices, [1] * len(indices), 1, 1)
    for slot in range(horizon):
        active = [(j, tasks[i]) for j, (i, s) in enumerate(options)
                  if s <= slot < s + tasks[i].duration]
        add([j for j, _ in active], [t.mechanics for _, t in active], 0, mechanic_capacity)
        for aircraft in sorted({t.aircraft for t in tasks}):
            idx = [j for j, t in active if t.aircraft == aircraft]
            add(idx, [1] * len(idx), 0, 1)
    cost = np.array([abs(s - tasks[i].preferred_start) for i, s in options], dtype=float)
    result = milp(c=cost, integrality=np.ones(n), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(np.array(rows), lower, upper),
                  options={'time_limit': 20, 'mip_rel_gap': 0})
    if result.x is None or result.status != 0:
        raise ValueError(f'No proven optimal schedule found (solver status {result.status})')
    schedule = {tasks[i].name: s for j, (i, s) in enumerate(options) if result.x[j] > 0.5}
    return schedule, float(result.fun)


def validate(schedule, tasks=TASKS, horizon=8, mechanic_capacity=3):
    """Independently check all modelled feasibility constraints."""
    if set(schedule) != {t.name for t in tasks} or len({t.name for t in tasks}) != len(tasks):
        return False
    for t in tasks:
        s = schedule[t.name]
        if not isinstance(s, (int, np.integer)) or s < t.earliest or s + t.duration > min(horizon, t.latest_finish):
            return False
    for slot in range(horizon):
        active = [t for t in tasks if schedule[t.name] <= slot < schedule[t.name] + t.duration]
        if sum(t.mechanics for t in active) > mechanic_capacity:
            return False
        if len({t.aircraft for t in active}) != len(active):
            return False
    return True


if __name__ == '__main__':
    solution, objective = solve()
    print('SYNTHETIC AIRCRAFT MAINTENANCE SCHEDULE (hourly slots)')
    print('Task                      Aircraft   Start  Finish  Mechanics')
    for task in sorted(TASKS, key=lambda t: (solution[t.name], t.aircraft)):
        s = solution[task.name]
        print(f'{task.name:<25} {task.aircraft:<10} {s:<6} {s+task.duration:<7} {task.mechanics}')
    print(f'Total absolute preferred-start deviation: {objective:.0f} slot(s)')
    print(f'Feasible: {validate(solution)}')
