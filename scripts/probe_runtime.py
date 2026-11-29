"""CPU inference cost probe with the same gated topology in int64 and float32."""

import argparse
from dataclasses import asdict
from pathlib import Path
import random
from statistics import median
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="results")
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    import torch
    from torch import nn
    from padic_nn.arithmetic import ModRing
    from padic_nn.models.parameterized import ModelSpace
    from padic_nn.models.torch_native import TorchNativeModel
    from padic_nn.utils.artifacts import RunArtifacts, write_json

    ring, space = ModRing(2, 4), ModelSpace("gated", input_width=2, width=2, depth=1)
    config = {"p": ring.p, "L": ring.precision, "space": asdict(space), "seed": 11,
              "batch_size": 64, "repeats": args.repeats, "replications": 3, "warmup": 10,
              "device": "cpu", "torch_threads": 1, "integer_validation_included": True}
    rng = random.Random(config["seed"])
    parameters = [rng.randrange(ring.modulus) for _ in range(space.parameter_count)]
    model = space.build(parameters, ring)
    exact = TorchNativeModel(model, ring)

    def real_linear(layer):
        linear = nn.Linear(len(layer.weight[0]), len(layer.weight))
        with torch.no_grad():
            linear.weight.copy_(torch.tensor(layer.weight, dtype=torch.float32))
            linear.bias.copy_(torch.tensor(layer.bias, dtype=torch.float32))
        return linear

    class RealShadow(nn.Module):
        """The same affine/product/residual graph over real floats, for cost only."""

        def __init__(self):
            super().__init__()
            from padic_nn.models.affine import AffineLayer
            self.encoder, self.decoder = real_linear(model.encoder), real_linear(model.decoder)
            self.branches = nn.ModuleList()
            self.outputs = nn.ModuleList()
            for block in model.blocks:
                self.branches.append(nn.ModuleList([
                    real_linear(AffineLayer(block.u, block.a)), real_linear(AffineLayer(block.v, block.b)),
                    real_linear(AffineLayer(block.c_matrix, block.c_bias))]))
                # M2 W has no bias; match its actual parameter count.
                output = nn.Linear(len(block.output[0]), len(block.output), bias=False)
                with torch.no_grad():
                    output.weight.copy_(torch.tensor(block.output, dtype=torch.float32))
                self.outputs.append(output)

        def forward(self, x):
            h = self.encoder(x)
            for (u, v, c), out in zip(self.branches, self.outputs):
                h = h + out(u(h)*v(h)+c(h))
            return self.decoder(h)

    real = RealShadow()
    x = torch.tensor([[rng.randrange(ring.modulus) for _ in range(space.input_width)]
                      for _ in range(config["batch_size"])], dtype=torch.int64)
    real_x = x.float()
    run = RunArtifacts("runtime_probe", config, args.output_root)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            assert exact(x).tolist() == [model(row, ring) for row in x.tolist()]
            # Integer modules also store a fixed residual scale and zero
            # output biases; these are buffers, not learned parameters.
            fixed_elements = len(model.blocks) * (space.width + 1)
            assert sum(buffer.numel() for buffer in exact.buffers()) - fixed_elements == space.parameter_count
            assert sum(parameter.numel() for parameter in real.parameters()) == space.parameter_count
            for _ in range(config["warmup"]):
                exact(x)
                real(real_x)
            samples = {"exact_int64": [], "real_float32": []}
            for _ in range(config["replications"]):
                for name, network, inputs in (("exact_int64", exact, x), ("real_float32", real, real_x)):
                    started = time.perf_counter()
                    for _ in range(config["repeats"]):
                        network(inputs)
                    samples[name].append((time.perf_counter()-started)/config["repeats"])
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
                exact(x)
            (run.path / "profiler_cpu.txt").write_text(profile.key_averages().table(sort_by="self_cpu_time_total", row_limit=20))
    except Exception as error:
        failure = {"status": "failed", "error_type": type(error).__name__, "error": str(error)}
        run.log(failure)
        run.finish(failure, {"external_data": False, "purpose": "inference cost only"})
        raise
    finally:
        torch.set_num_threads(old_threads)
    ratio = median(samples["exact_int64"]) / median(samples["real_float32"])
    result = {"seconds_per_forward_replications": samples,
              "exact_to_real_median_ratio": ratio,
              "parameter_count_both": space.parameter_count,
              "native_tensor_storage_bytes": sum(x.numel()*x.element_size() for x in exact.buffers()),
              "real_parameter_storage_bytes": sum(x.numel()*x.element_size() for x in real.parameters()),
              "comparison_scope": "same polynomial gated topology; numerical functions and validation overhead differ",
              "quality_comparison": False, "CUDA_tested": False,
              "tenfold_cost_stop_triggered": ratio > 10,
              "LLM_go": False}
    run.log(result)
    env = __import__("json").loads((run.path / "environment.json").read_text())
    env.update({"backend": "exact_cpu_torch_int64 and real float32 control", "dtype": "per-network int64 / float32"})
    write_json(run.path / "environment.json", env)
    print(run.finish(result, {"inputs": x.tolist(), "parameters": parameters,
                              "external_data": False, "purpose": "inference cost only"}))
    print(f"exact / real median forward time: {ratio:.2f}x")


if __name__ == "__main__":
    main()
