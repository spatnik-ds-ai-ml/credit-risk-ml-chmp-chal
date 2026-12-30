# Aircraft maintenance scheduling | Operations Research portfolio demo

A compact **mixed-integer linear programming (MILP)** example inspired by maintenance planning and resource allocation challenges in aviation. Built as an independent learning project for a Data Scientist application to **KLM Engineering & Maintenance (vacancy 22876)**.

> **Important:** All aircraft identifiers, maintenance tasks, durations, capacities, and preferences are **synthetic illustrative data**. This is **not** a KLM model, real maintenance guidance, or a production-ready maintenance planning system.

## Business question

Given a set of maintenance tasks, when should each task start so that:

- every task is scheduled once within its allowed time window;
- simultaneous work does not exceed the number of available mechanics;
- the same aircraft is not assigned overlapping tasks; and
- preferred start times are respected as closely as possible?

## Model

Binary decision variable `x[i,s] = 1` if maintenance task `i` starts in hourly slot `s`.

**Objective:** minimize `sum(abs(s - preferred_start[i]) * x[i,s])` across tasks and feasible starts.

**Constraints:**
1. `sum_s x[i,s] = 1` for every task.
2. For each time slot, `sum_(i,s active) mechanics[i] * x[i,s] <= mechanic_capacity`.
3. For each aircraft and time slot, `sum_(i,s active on aircraft) x[i,s] <= 1`.
4. Start choices respect each task's earliest start and latest finish.

Implemented with `scipy.optimize.milp` (HiGHS solver). The model uses exact binary optimization rather than a greedy scheduling heuristic.

## Run

Python 3.10+ recommended:

```bash
python -m pip install -r requirements.txt
python scheduler.py
python -m unittest discover -s tests -v
```

The command prints a feasible schedule, its objective value and an independent constraint check. The solver raises an error for infeasible scenarios.

## Example inputs

Five illustrative maintenance jobs across three aircraft, an eight-hour planning horizon, and a shared capacity of three mechanics. Each task specifies duration, mechanic demand, earliest start, latest finish and preferred start. Edit `TASKS` in `scheduler.py` to experiment with other scenarios.

## What this demonstrates

- Translating a planning question into a binary optimization model.
- Explicit resource and aircraft non-overlap constraints.
- Testing model feasibility independently from the optimizer.
- A small, reproducible Python project with automated unit tests.

## Limitations and potential extensions

This teaching example deliberately excludes mechanic skills, task precedence, hangar bays, shifts, spare parts, uncertainty, aircraft availability, flight disruption costs, and regulatory maintenance requirements. It does **not** establish experience with production aviation optimization. Potential next steps: introduce technician skills and shifts, precedence constraints, scenario analysis, and a comparison with a simple heuristic.

## Repository placement

Copy this folder into your existing GitHub repository as `maintenance_scheduler/`, keeping the current credit-risk project untouched. Run from inside this folder as shown above.
