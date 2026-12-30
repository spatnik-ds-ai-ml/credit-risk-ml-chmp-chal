import unittest
from scheduler import TASKS, Task, solve, validate


class SchedulerTests(unittest.TestCase):
    def test_default_solution_feasible(self):
        schedule, cost = solve()
        self.assertTrue(validate(schedule))
        self.assertGreaterEqual(cost, 0)
        self.assertEqual(len(schedule), len(TASKS))

    def test_capacity_one_infeasible(self):
        with self.assertRaises(ValueError):
            solve(mechanic_capacity=1)

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            solve((Task('impossible', 'A', 3, 1, 0, 2, 0),))

    def test_detect_overlapping_aircraft(self):
        bad = {t.name: 0 for t in TASKS}
        self.assertFalse(validate(bad))

    def test_empty_tasks(self):
        self.assertEqual(solve(()), ({}, 0.0))


if __name__ == '__main__':
    unittest.main()
