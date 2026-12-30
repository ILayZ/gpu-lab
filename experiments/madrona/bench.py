"""Standalone Madrona Escape Room throughput, no game-pilot imports."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

UPSTREAM = "21f674951c68888045c824b5b981e158975f9e90"
ENGINE = "b46e6ab782cfd06956c35cb2ae42351a3fb5f38c"


def rate(worlds, steps, seconds):
    if worlds < 1 or steps < 1 or not 0 < seconds < float("inf"):
        raise ValueError("invalid measurement")
    return worlds * steps / seconds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    p.add_argument("--worlds", type=int, required=True)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--render", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not 1 <= a.worlds <= 8192 or not 5 <= a.steps <= 600 or not 1 <= a.repeats <= 3:
        p.error("bounded benchmark sizes only")
    if a.render and a.backend != "gpu":
        p.error("render comparison is GPU only")
    import torch
    import madrona_escape_room as env
    gpu = a.backend == "gpu"
    device = torch.device("cuda:0" if gpu else "cpu")
    if gpu and (not torch.cuda.is_available() or torch.cuda.device_count() != 1
                or "RTX 4090" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("expected exactly one RTX 4090; no CPU fallback")
    torch.set_num_threads(1)
    sync = torch.cuda.synchronize if gpu else lambda: None
    sync()
    started = time.perf_counter()
    sim = env.SimManager(
        exec_mode=env.madrona.ExecMode.CUDA if gpu else env.madrona.ExecMode.CPU,
        gpu_id=0, num_worlds=a.worlds, rand_seed=5,
        auto_reset=True, enable_batch_renderer=a.render,
    )
    actions = sim.action_tensor().to_torch()
    if tuple(actions.shape) != (a.worlds, 2, 4) or actions.device.type != device.type:
        raise RuntimeError(f"unexpected action tensor: {actions.shape}, {actions.device}")
    sync()
    init_s = time.perf_counter() - started
    # Reuse an identical, seeded CPU-generated sequence on both backends.
    # Transfer is outside the measurement; action tensor copy and simulation are inside.
    gen = torch.Generator(device="cpu").manual_seed(17)
    batch = torch.stack(
        [torch.randint(0, high, (20 + a.steps, a.worlds, 2), generator=gen,
                       dtype=torch.int32) for high in (4, 8, 5, 2)], dim=-1
    ).to(device)
    for i in range(20):
        actions.copy_(batch[i])
        sim.step()
    sync()
    times = []
    for _ in range(a.repeats):
        start = time.perf_counter()
        for i in range(a.steps):
            actions.copy_(batch[20+i])
            sim.step()
        sync()
        times.append(time.perf_counter() - start)
    # Touch observations after timing; confirm shape and device.
    rewards = sim.reward_tensor().to_torch()
    if rewards.numel() != a.worlds * 2 or rewards.device.type != device.type:
        raise RuntimeError("unexpected reward tensor")
    if not bool(torch.isfinite(rewards).all().item()):
        raise RuntimeError("nonfinite reward")
    render_shape = None
    if a.render:
        rgb = sim.rgb_tensor().to_torch()
        render_shape = list(rgb.shape)
        if not rgb.numel():
            raise RuntimeError("empty rendered observations")
    free_total = list(torch.cuda.mem_get_info()) if gpu else None
    report = {
        "upstream": UPSTREAM, "engine": ENGINE, "backend": a.backend,
        "worlds": a.worlds, "agents_per_world": 2, "steps_per_repeat": a.steps,
        "repeats": a.repeats, "warmup_steps": 20, "seed": 17, "world_seed": 5,
        "auto_reset": True, "render": a.render, "rgb_shape": render_shape,
        "initialization_s": init_s, "seconds": times,
        "world_steps_per_s": [rate(a.worlds, a.steps, t) for t in times],
        "median_world_steps_per_s": statistics.median(rate(a.worlds, a.steps, t) for t in times),
        "gpu_name": torch.cuda.get_device_name(0) if gpu else None,
        "gpu_memory_free_total_bytes_after_run": free_total,
        "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "python": platform.python_version(), "platform": platform.platform(),
        "reward_sum_after_run": float(rewards.sum().item()),
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.output)
    print(f"{a.backend} {a.worlds} worlds, render={a.render}: {report['median_world_steps_per_s']:.0f} world steps/s")


if __name__ == "__main__":
    main()
