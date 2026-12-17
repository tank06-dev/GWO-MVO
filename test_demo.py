"""Kiểm tra quy tắc demo và tính đồng bộ của khung hình. Chạy python -m unittest test_demo."""

import unittest

import numpy as np

from algorithms import run_gwo, run_mvo
from problems import DEMO_CATALOG, PROBLEM_CHOICES, demo_algorithms, get_problem


class DemoTests(unittest.TestCase):
    def test_modes(self):
        expected = {
            "sphere": {"GWO", "MVO", "BOTH"},
            "spring": {"GWO"},
            "optical_buffer": {"GWO"},
            "gear_train": {"MVO"},
            "welded_beam": {"MVO"},
        }
        self.assertEqual({key for key, _ in PROBLEM_CHOICES}, set(expected))
        for key, allowed in expected.items():
            for mode in ("BOTH", "GWO", "MVO", "invalid"):
                with self.subTest(key=key, mode=mode):
                    if mode in allowed:
                        self.assertEqual(
                            demo_algorithms(key, mode), ("GWO", "MVO") if mode == "BOTH" else (mode,)
                        )
                    else:
                        with self.assertRaises(ValueError):
                            demo_algorithms(key, mode)

    def test_snapshots(self):
        for key, _ in PROBLEM_CHOICES:
            problem = get_problem(key)
            for algo, run in (("GWO", run_gwo), ("MVO", run_mvo)):
                if algo not in DEMO_CATALOG[key][1]:
                    continue
                with self.subTest(key=key, algo=algo):
                    r = run(
                        problem.fitness_fn,
                        problem.lb,
                        problem.ub,
                        n_agents=10,
                        max_iter=99,
                        seed=42,
                        is_integer=problem.is_integer,
                        objective_func=problem.objective_fn,
                    )
                    steps = [s.iteration for s in r.snapshots]
                    self.assertEqual(steps, sorted(set(steps)))
                    self.assertEqual(steps[:12], list(range(1, 13)))
                    self.assertEqual(steps[-1], 99)
                    self.assertLessEqual(len(steps), 60)
                    for snap in r.snapshots:
                        i = snap.iteration - 1
                        np.testing.assert_array_equal(snap.best_pos, r.best_pos_history[i])
                        self.assertEqual(problem.fitness_fn(snap.best_pos), r.best_history[i])
                        np.testing.assert_allclose(
                            snap.fitness, [problem.fitness_fn(x) for x in snap.population]
                        )
                    np.testing.assert_array_equal(r.final_population, r.snapshots[-1].population)
                    np.testing.assert_array_equal(r.best_x, r.snapshots[-1].best_pos)


if __name__ == "__main__":
    unittest.main()
