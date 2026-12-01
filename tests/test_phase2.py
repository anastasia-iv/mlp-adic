import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from padic_nn.arithmetic import ModRing
from padic_nn.phase2.diagnostics import feasibility, exhaustive_table_oracle, metrics, failure_label
from padic_nn.phase2.statistics import paired, holm

try:
    import torch
except ImportError:
    torch = None


class DiagnosticTests(unittest.TestCase):
    def test_pair_count_and_rigorous_but_possibly_loose_bound(self):
        ring = ModRing(2, 2)
        # x=0,2 agree mod2 but targets have different parity. At level2
        # the modal groups split, yet their output parities must still agree.
        pairs = [[[0], [0]], [[2], [1]]]
        diagnostic = feasibility(pairs, ring)
        self.assertEqual([r["C_k"] for r in diagnostic["levels"]], [1, 0])
        self.assertEqual([r["U_k"] for r in diagnostic["levels"]], [.5, 1])
        oracle = exhaustive_table_oracle(pairs, ring)
        self.assertEqual(oracle["tables"], 64)
        self.assertEqual(oracle["best_Acc_k"], [.5, .5])
        self.assertEqual(oracle["bound_tight_at_k"], [True, False])
        self.assertEqual(failure_label(diagnostic)["label"], "unrealizable")
        with self.assertRaises(ValueError):
            exhaustive_table_oracle(pairs, ModRing(2, 8))

    def test_compatible_bound_attained_and_valuation_zero_distinct(self):
        ring = ModRing(2, 2)
        pairs = [[[x], [x*x % 4]] for x in range(4)]
        self.assertEqual(exhaustive_table_oracle(pairs, ring)["best_Acc_k"], [1, 1])
        result = metrics([[0], [3], [0], [1]], pairs, ring)
        self.assertEqual(result["exact_residual_coordinates"], 3)
        self.assertEqual(result["finite_valuation_counts"], {1: 1})
        self.assertEqual(result["Acc_k"], [1, .75])
        self.assertEqual(result["normalized_padic_error"], .125)

    def test_stats_keep_pairs_and_correct_multiple_tests(self):
        result = paired({str(k): 1 for k in range(5)}, {str(k): 0 for k in range(5)}, resamples=100)
        self.assertEqual(result["p_value"], 2/32)
        self.assertEqual(result["differences"], [1]*5)
        self.assertEqual(holm([.01, .04, .03]), [.03, .06, .06])
        with self.assertRaises(ValueError):
            paired({"a": 1}, {"b": 1})


@unittest.skipIf(torch is None, "optional torch unavailable")
class Phase2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_backend_bigint_property_cases_and_overflow_boundaries(self):
        from padic_nn.phase2.backend import ExactBackend, bounds, I32
        from padic_nn.phase2.g0 import oracle_affine
        rng = random.Random(812)
        for p, level in ((2, 1), (2, 8), (2, 10), (3, 3), (3, 5), (5, 3), (5, 5)):
            q = p**level
            for k in (1, 31, 32, 33, 257):
                values = [0, q-1, -1, -(q//2), q//2]
                x = [[[rng.choice(values) for _ in range(k)] for _ in range(2)] for _ in range(3)]
                w = [[[rng.choice(values) for _ in range(k)] for _ in range(4)] for _ in range(3)]
                b = [[q-1]*4]*3
                out = ExactBackend(q).public_affine(*(torch.tensor(t) for t in (x, w, b)))
                self.assertEqual(out.tolist(), oracle_affine(x, w, b, q))
            if q <= 256:
                max_k = I32//(q//2)**2
                self.assertLessEqual(bounds(q, max_k, "triton")["dot_bound"], I32)
                with self.assertRaises(OverflowError):
                    bounds(q, max_k+1, "triton")
        # Force the chunked path on CPU: full dot would overflow INT64.
        q = 2**31
        a = torch.full((1, 2, 33), q-1, dtype=torch.int64)
        b = torch.full((1, 1), q-1, dtype=torch.int64)
        out = ExactBackend(q).public_affine(a, a[:, :1], b)
        self.assertEqual(out.tolist(), [[[32], [32]]])
        with self.assertRaises(ValueError):
            ExactBackend(257, "triton")
        with self.assertRaises(TypeError):
            ExactBackend(16).canonical(torch.tensor([1.0]))

    def test_signed_int8_storage_and_non_power_of_two_moduli(self):
        from padic_nn.phase2.backend import pack_int8
        for q in (2, 4, 9, 16, 25, 27, 64, 125, 243, 256):
            raw = torch.arange(-2*q, 2*q, dtype=torch.int64)
            packed = pack_int8(raw, q)
            self.assertEqual(packed.dtype, torch.int8)
            self.assertTrue(packed.is_contiguous())
            self.assertTrue(bool((packed.to(torch.int64).remainder(q) == raw.remainder(q)).all()))
            self.assertEqual(int(packed.min()), -(q//2))
            self.assertEqual(int(packed.max()), (q-1)//2)
        with self.assertRaises(ValueError):
            pack_int8(torch.tensor([1]), 257)
        with self.assertRaises(TypeError):
            pack_int8(torch.tensor([1.0]), 16)

    def test_all_batched_models_and_parameter_projection(self):
        from padic_nn.phase2.models import Space, forward
        rng = random.Random(1)
        for p, level in ((2, 4), (3, 3), (5, 3)):
            ring = ModRing(p, level)
            for family in ("affine", "scalar", "gated", "polynomial", "digit"):
                space = Space(family, 2, 7, 2)
                theta = [[rng.randrange(-ring.modulus, ring.modulus) for _ in range(space.count(level))] for _ in range(3)]
                x = [[rng.randrange(ring.modulus) for _ in range(2)] for _ in range(7)]
                result = forward(space, torch.tensor(theta), torch.tensor(x), ring)
                expected = [[space.reference(t, a, ring) for a in x] for t in theta]
                self.assertEqual(result.tolist(), expected)
                lower = ModRing(p, level-1)
                reduced = [t[:space.count(level-1)] for t in theta] if family == "digit" else theta
                low = forward(space, torch.tensor(reduced), torch.tensor(x), lower)
                self.assertEqual(result.remainder(lower.modulus).tolist(), low.tolist())

    def test_split_seeds_noise_and_projection(self):
        from padic_nn.phase2.data import teacher_data
        from padic_nn.phase2.models import Space
        ring, space = ModRing(2, 4), Space("gated", 2, 2, 1)
        data, manifest = teacher_data(space, ring, 1, 2, [8, 4, 4])
        self.assertEqual((data, manifest), teacher_data(space, ring, 1, 2, [8, 4, 4]))
        keys = [tuple(x) for pairs in data.values() for x, _ in pairs]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertFalse(any(value["incompatible_observed_pairs"] for value in manifest["diagnostics"].values()))
        noisy, noisy_manifest = teacher_data(space, ring, 1, 2, [8, 4, 4], noise=1)
        self.assertNotEqual(noisy, data)
        self.assertEqual(noisy_manifest["teacher"], manifest["teacher"])
        with self.assertRaises(ValueError):
            teacher_data(space, ModRing(2, 1), 1, 2, [8, 4, 4])

    def test_mod_p_linear_system_and_actual_polynomial_lift(self):
        from padic_nn.phase2.search import solve_mod_p, jacobian_lift
        from padic_nn.phase2.models import Space, forward
        self.assertEqual(solve_mod_p([[1, 1], [2, 2]], [1, 2], 3), ([1, 0], 1))
        self.assertEqual(solve_mod_p([[1, 1], [2, 2]], [1, 0], 3), (None, 1))
        ring, space = ModRing(3, 3), Space("affine", 1, 1, 1)
        # F=1*x+0 agrees mod3 with target 4*x+3.
        x, theta = torch.tensor([[0], [1], [2]]), [1, 0]
        y = torch.tensor([[3], [7], [11]])
        pred = forward(space, torch.tensor([theta]), x, ring)[0]
        candidate, cost, log = jacobian_lift(space, theta, pred, x, y, ring, "safe", 100, 2)
        self.assertTrue(log["solvable"])
        self.assertEqual(log["rank"], 2)
        self.assertEqual(cost, 2)
        refined = forward(space, torch.tensor([candidate]), x, ring)[0]
        self.assertTrue(bool(((refined-y) % 9 == 0).all()))

    def test_jacobian_cannot_break_frozen_parameter_coset(self):
        from padic_nn.phase2.search import jacobian_lift, train
        from padic_nn.phase2.models import Space, forward
        ring, space, theta = ModRing(2, 3), Space("affine", 1, 1, 1), [1, 0]
        x, y = torch.tensor([[0], [1]]), torch.tensor([[2], [3]])
        prediction = forward(space, torch.tensor([theta]), x, ring)[0]
        candidate, cost, info = jacobian_lift(space, theta, prediction, x, y, ring, "safe", 100, 4, min_digit=2)
        self.assertIsNone(candidate)
        self.assertEqual(cost, 0)
        self.assertIn("frozen", info["reason"])
        pairs = [[[0], [2]], [[1], [3]]]
        result = train(space, ring, pairs, theta, "jacobian", max_evaluations=12, min_digit=2)
        for field in ("current", "best", "last"):
            self.assertEqual([v % 4 for v in result[field]], theta)

    def test_validation_work_is_charged_at_tiny_and_normal_budgets(self):
        from padic_nn.phase2.search import train
        from padic_nn.phase2.models import Space
        ring, space = ModRing(2, 3), Space("affine", 1, 1, 1)
        pairs, validation = [[[0], [1]], [[1], [2]]], [[[2], [3]]]
        for method in ("coordinate_digit", "block_digit", "population", "jacobian", "ste"):
            for budget in (1, 2, 3, 5, 17):
                result = train(space, ring, pairs, [1, 1], method, max_evaluations=budget,
                               batch_size=4, validation_pairs=validation, validation_every=2)
                self.assertEqual(result["exact_forwards"], budget)
                self.assertEqual(result["training_candidate_forwards"]+result["validation_forwards"], budget)
                self.assertEqual(result["sample_forwards"], 2*result["training_candidate_forwards"]+result["validation_forwards"])
                self.assertEqual(result["accepted_steps"]+result["failed_changes"]+result["unchanged_proposals"], result["attempted_changes"])
                if budget >= 2:
                    self.assertIsNotNone(result["threshold_validation_Acc_k"][-1])
                    self.assertEqual(result["threshold_validation_Acc_k"][-1]["exact_forwards"], 2)

    def test_optimizer_budgets_seed_reproducibility_frozen_digits(self):
        from padic_nn.phase2.search import train
        from padic_nn.phase2.models import Space
        ring, space = ModRing(2, 3), Space("gated", 2, 2, 1)
        initial = [1]*space.count(3)
        pairs = [[[x, y], [(x*y+1) % 8]] for x in range(4) for y in range(2)]
        for method in ("coordinate_digit", "block_digit", "population", "jacobian", "ste"):
            result = train(space, ring, pairs, initial, method, max_evaluations=13, batch_size=4, min_digit=1)
            self.assertEqual(result["exact_forwards"], 13)
            self.assertEqual(len(result["best"]), len(initial))
            self.assertTrue(all(v % 2 == 1 for v in result["best"]))
            again = train(space, ring, pairs, initial, method, max_evaluations=13, batch_size=4, min_digit=1)
            self.assertEqual(result["best"], again["best"])
            self.assertEqual(result["last"], again["last"])

    def test_sequence_splits_and_rollout_algebraic_oracle(self):
        from padic_nn.phase2.data import sequence_data
        from padic_nn.phase2.controls import rollout_metrics
        ring = ModRing(3, 3)
        data, manifest = sequence_data(ring, 1, [3, 2, 2], 16, "nonlinear")
        self.assertEqual(len({s for split in data.values() for s in split["starts"]}), 7)
        self.assertIn("cross_split_transition_pairs", manifest["collisions"]["test"])
        def exact(rows, hidden=None):
            return [[(s*u+1+s*s) % 27] for s, u in rows], None
        report = rollout_metrics(data["test"]["trajectories"], ring, exact)
        self.assertEqual(report["multistep_fully_exact"], 1)
        self.assertEqual(report["first_error_time"], [None, None])
        self.assertEqual(report["max_t_padic_error"], [0, 0])

    def test_equal_rational_prefix_losses_do_not_create_false_improvements(self):
        from padic_nn.phase2.search import losses
        predictions = torch.zeros((2, 90, 1), dtype=torch.int64)
        predictions[0, :5, 0] = 9       # counts [0,0,5]
        predictions[1, 0, 0] = 3
        predictions[1, 1:4, 0] = 9     # counts [0,1,4]
        values = losses(predictions, torch.zeros((90, 1), dtype=torch.int64), ModRing(3, 3))
        self.assertEqual(float(values[0]), 5/270)
        self.assertEqual(float(values[0]), float(values[1]))

    def test_controls_mlp_gru_lowbit_cpu(self):
        from padic_nn.phase2.data import sequence_data
        from padic_nn.phase2.controls import fit_control
        data, _ = sequence_data(ModRing(2, 3), 2, [3, 2, 2], 4)
        for kind in ("real_mlp", "real_gru", "lowbit_ste"):
            for loss in ("digit_ce", "residue_mse"):
                result = fit_control(data, ModRing(2, 3), 1, 50, 2, kind=kind, loss=loss)
                self.assertFalse(result["native_forward"])
                self.assertEqual(result["backward_evaluations"], 2)
                self.assertIn("rollout", result["metrics"]["test"])

    def test_dry_run_never_initializes_gpu_and_config_guard(self):
        from padic_nn.phase2.runner import main, validate_config
        from padic_nn.phase2 import BASELINE
        with patch("torch.cuda.init", side_effect=AssertionError("CUDA must not initialize")), contextlib.redirect_stdout(io.StringIO()) as output:
            main(["--config", "configs/stage2/g1_small.yaml", "--dry-run"])
        self.assertFalse(json.loads(output.getvalue())["gpu_initialized"])
        with self.assertRaises(ValueError):
            validate_config({"stage": "G1", "baseline_sha": BASELINE, "seeds": [1]})

    def test_all_shipped_configs_validate_without_gpu(self):
        import yaml
        from padic_nn.phase2.runner import main, validate_config
        with patch("torch.cuda.init", side_effect=AssertionError("no GPU")), patch("torch.cuda.set_device", side_effect=AssertionError("no GPU")):
            for path in sorted(Path("configs/stage2").glob("*.yaml")):
                with contextlib.redirect_stdout(io.StringIO()):
                    main(["--config", str(path), "--dry-run"])
        config = yaml.safe_load(Path("configs/stage2/cpu_smoke.yaml").read_text())
        config["counts"] = [8, 8, 8]
        with self.assertRaisesRegex(ValueError, "complete input vectors"):
            validate_config(config)
        config["counts"] = [8, 4]
        with self.assertRaisesRegex(ValueError, "three positive integers"):
            validate_config(config)

    def test_transfer_and_sequence_runner_and_artifacts_cpu(self):
        from padic_nn.phase2.runner import run_transfer, run_sequence
        from padic_nn.phase2.artifacts import Run
        from padic_nn.phase2 import BASELINE
        common = {"baseline_sha": BASELINE, "smoke_only": True, "seeds": [1], "backend": "safe", "counts": [4, 2, 2],
                  "budget": {"exact_forwards": 8, "candidate_batch": 3}, "optimizers": ["population"]}
        with tempfile.TemporaryDirectory() as directory:
            config = {**common, "stage": "G3", "variants": ["scratch", "freeze_zero", "freeze_random", "reopt_random", "independent"],
                      "cases": [{"p": 2, "levels": [1, 2, 3], "teacher": {"family": "gated", "input_width": 2, "width": 2, "depth": 1}}]}
            run = Run(directory, config, "cpu")
            results = run_transfer(config, run, "cpu")
            run.finish(results)
            self.assertTrue((run.path/"checksums.json").exists())
            self.assertTrue(all(row["total_exact_forwards"] == 8 for row in results))
            for row in results:
                if row["variant"].startswith("freeze"):
                    self.assertTrue(all(stage["trained_parameter_prefix_preserved"] for stage in row["stages"][1:]))
            import runpy
            import sys
            reporter = runpy.run_path("scripts/report_stage2.py")
            report_path = Path(directory)/"transfer_report.json"
            with patch.object(sys, "argv", ["report_stage2.py", str(run.path), "--output", str(report_path)]):
                reporter["main"]()
            comparisons = json.loads(report_path.read_text())["comparisons"]
            self.assertEqual(len(comparisons), 12)
            self.assertTrue(all(row["reference"] == "scratch" for row in comparisons))
            seq = {**common, "stage": "G4", "counts": [3, 2, 2], "cases": [{"p": 2, "L": 3, "length": 4,
                   "students": [{"family": "gated", "input_width": 2, "width": 2, "depth": 1}]}]}
            results = run_sequence(seq, Run(directory, seq, "cpu"), "cpu")
            self.assertEqual(results[-1]["kind"], "deterministic_algebraic")
            self.assertEqual(results[-1]["metrics"]["test"]["rollout"]["multistep_fully_exact"], 1)

    def test_cpu_certificate_cannot_authorize_gpu_and_g5_closed(self):
        from padic_nn.phase2.artifacts import validate_certificate, dump
        from padic_nn.phase2.tabular import validate_gates
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"certificate.json"
            dump(path, {"status": "passed", "mismatches": 0, "device_type": "cpu"})
            with self.assertRaises(ValueError):
                validate_certificate(path, 16, "safe", "cpu")
            with patch("padic_nn.phase2.artifacts.environment", side_effect=AssertionError("must reject before CUDA query")):
                with self.assertRaises(ValueError):
                    validate_certificate(path, 16, "safe", "cuda:0")
            with self.assertRaises(ValueError):
                validate_gates(None)

    def test_g5_codebook_selection_has_no_test_inputs_and_is_serializable(self):
        from padic_nn.phase2.tabular import run_tabular
        from padic_nn.phase2 import runner, controls, BASELINE
        from padic_nn.phase2.artifacts import Run
        train_one, fit_control = runner.train_one, controls.fit_control
        def guarded_native(config, space, ring, splits, *args, **kwargs):
            self.assertEqual(set(splits), {"train", "validation"})
            return train_one(config, space, ring, splits, *args, **kwargs)
        def guarded_real(splits, *args, **kwargs):
            self.assertEqual(set(splits), {"train", "validation"})
            return fit_control(splits, *args, **kwargs)
        config = {"stage": "G5", "baseline_sha": BASELINE, "smoke_only": True, "seeds": [1], "backend": "safe",
                  "dataset_path": "datasets/iris/iris.data", "budget": {"exact_forwards": 2, "candidate_batch": 4},
                  "optimizers": ["population"], "controls": ["real_mlp"], "control_losses": ["residue_mse"],
                  "cases": [{"p": 2, "L": 2, "student": {"family": "gated", "input_width": 4, "width": 2, "depth": 1}, "encodings": ["canonical"]}]}
        with tempfile.TemporaryDirectory() as directory:
            run = Run(directory, config, "cpu")
            with patch.object(runner, "train_one", guarded_native), patch.object(controls, "fit_control", guarded_real):
                results = run_tabular(config, run, "cpu")
            run.finish(results)
            result = results[0]
            self.assertEqual(len(result["all_validation_candidates"]), 6)
            self.assertEqual(result["total_exact_forwards_including_reports"], 45)
            self.assertIn("test", result["classification"])
            self.assertEqual(sum("test" in t["result"]["metrics"] for t in result["controls"][0]["all_validation_candidates"]), 1)
            self.assertEqual(result["controls"][0]["search_report_forwards"], 13)
