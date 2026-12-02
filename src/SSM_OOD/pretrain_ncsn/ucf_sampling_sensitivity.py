"""UCF-Full MS-ALD trajectory diagnostics and feature generation."""

import argparse
import csv
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import torch_npu

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "src/SSM_OOD")]
from MOScoreNet import ncsn_trans
from utils.tools import process_feat

TRAIN_LIST = REPO / "list/UCF/full/ucf_CLIP_rgb.csv"
CHECKPOINTS = REPO / "model/NCSN_pretrain/ucf"
DATASET_ROOT = REPO.parent / "datasets/ucf"
FEATURE_ROOT = DATASET_ROOT / "UCFClipFeatures"
SIGMAS = np.geomspace(1.5, 0.01, 10).astype(np.float32)
LENGTH, WIDTH = 256, 512
BASE_LR, BASE_STEPS = 8e-7, 100
STEP_COUNTS = (50, BASE_STEPS, 200)
LEARNING_RATES = (4e-7, BASE_LR, 1.6e-6)
CONFIGS = [(BASE_LR, steps) for steps in STEP_COUNTS]
CONFIGS += [(lr, BASE_STEPS) for lr in LEARNING_RATES if lr != BASE_LR]
METRICS = ("mean", "std", "rms_from_source")


def choose_videos(rows, count, seed):
    by_video = {}
    for path, label in rows:
        video = path.parent / path.stem.rsplit("__", 1)[0]
        by_video.setdefault(video, []).append((path, label))
    rng = random.Random(seed)
    return [rng.choice(crops) for crops in rng.sample(list(by_video.values()), count)]


def load_batch(rows, device):
    features, lengths = [], []
    for path, _ in rows:
        clip = np.load(path).reshape(-1, WIDTH)
        feature, length = process_feat(clip, LENGTH)
        features.append(feature)
        lengths.append(length)
    return torch.as_tensor(np.stack(features), dtype=torch.float32, device=device), lengths


def measure(points, source, valid, counts):
    # Center each video's moments on its own valid frames.
    mean = torch.where(valid, points, 0.0).sum((1, 2)) / counts
    variance = torch.where(valid, (points - mean[:, None, None]).square(), 0.0).sum((1, 2)) / counts
    rms = torch.where(valid, (points - source).square(), 0.0).sum((1, 2)) / counts
    return torch.stack((mean, variance.sqrt(), rms.sqrt()), dim=1)


@torch.no_grad()
def anneal(model, source, lengths, start, lr, steps, seed, trace=False):
    torch.npu.manual_seed(seed)
    points = source + SIGMAS[start].item() * torch.randn_like(source)
    if trace:
        valid = torch.arange(LENGTH, device=source.device)[None, :, None] < torch.tensor(
            lengths, device=source.device
        )[:, None, None]
        counts = valid.sum((1, 2)) * WIDTH
        history = [measure(points, source, valid, counts)]
    for stage, sigma in enumerate(SIGMAS[start:], start=start):
        # Pair random draws across configurations at the same stage.
        torch.npu.manual_seed(seed + stage + 1)
        levels = source.new_full((len(source),), float(sigma))
        rate = lr * (float(sigma) / float(SIGMAS[-1])) ** 2
        noise_std = (2 * rate) ** 0.5
        for _ in range(steps):
            points = points + rate * model(points, levels) + noise_std * torch.randn_like(points)
            if trace:
                history.append(measure(points, source, valid, counts))
    if trace:
        return torch.stack(history).cpu().numpy()
    return points.cpu().numpy()


def run_sampling(groups, models, args, lr, steps, output, trace=False):
    traces, batches_done = [], 0
    csv_name = "trajectories.csv" if trace else "train.csv"
    torch.npu.synchronize()
    started = perf_counter()
    with TemporaryDirectory(prefix=".ms_ald-", dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        staging.mkdir()
        with (staging / csv_name).open("w", newline="") as handle:
            writer = csv.writer(handle)
            if trace:
                writer.writerow(["path", "label", "step", "sigma_idx", "sigma", *METRICS])
            else:
                writer.writerow(["path", "label", "sigma_idx"])
            for group, rows in groups.items():
                for offset in range(0, len(rows), args.batch_size):
                    batch = rows[offset:offset + args.batch_size]
                    source, lengths = load_batch(batch, args.device)
                    for start in ([0] if trace else range(len(SIGMAS))):
                        seed = args.seed + 1000 * batches_done + 20 * start
                        values = anneal(models[group], source, lengths, start, lr, steps, seed, trace)
                        if trace:
                            traces.append(values)
                            for i, (path, label) in enumerate(batch):
                                for step, stats in enumerate(values[:, i]):
                                    stage = max(0, step - 1) // steps
                                    writer.writerow([path, label, step, stage, SIGMAS[stage], *stats])
                        else:
                            if not np.isfinite(values).all():
                                raise ValueError(f"Non-finite sample in {group} batch {offset}, sigma_idx={start}")
                            for (path, label), feature, length in zip(batch, values, lengths):
                                relative = Path(f"sample_{start:02d}") / path.relative_to(FEATURE_ROOT)
                                target = staging / relative
                                target.parent.mkdir(parents=True, exist_ok=True)
                                np.save(target, feature[:length])
                                writer.writerow([output / relative, label, start])
                    batches_done += 1
                    if batches_done % 10 == 0:
                        print(f"{group}: {offset + len(batch)}/{len(rows)} source features", flush=True)
        staging.rename(output)
    torch.npu.synchronize()
    elapsed = perf_counter() - started
    count = sum(map(len, groups.values()))
    print(f"T={steps}, lr={lr:g}: {count} sources in {elapsed:.2f} s -> {output / csv_name}", flush=True)
    return np.concatenate(traces, axis=1) if trace else elapsed


def plot_trajectories(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.0), layout="constrained")
    colors = ("#0072B2", "#343434", "#D55E00")
    styles = ("--", "-", "-.")
    for row, (metric, ylabel) in enumerate(((1, "Feature standard deviation"), (2, "RMS from source"))):
        for column, configs in enumerate((
            [(lr, BASE_STEPS) for lr in LEARNING_RATES],
            [(BASE_LR, steps) for steps in STEP_COUNTS],
            [(BASE_LR, max(STEP_COUNTS))],
        )):
            axis = axes[row, column]
            for i, (lr, steps) in enumerate(configs):
                values = results[lr, steps][:, :, metric]
                if column == 2:
                    values = values[:steps + 1]
                low, median, high = np.quantile(values, [0.25, 0.5, 0.75], axis=1)
                x = np.arange(len(values))
                label = f"Base step size {lr:g}" if column == 0 else f"T = {steps}"
                if column < 2:
                    x = x / steps
                style = 2 if column == 2 else i
                axis.plot(x, median, color=colors[style], linestyle=styles[style], label=label)
                axis.fill_between(x, low, high, color=colors[style], alpha=0.12)
            if column < 2:
                for stage in range(1, len(SIGMAS)):
                    axis.axvline(stage, color="0.85", lw=0.6, zorder=0)
                axis.set(xticks=range(0, 11, 2), xlabel="Noise stages completed")
                if row == 0:
                    axis.legend(frameon=False, fontsize=8)
            else:
                for steps in STEP_COUNTS:
                    axis.axvline(steps, color="0.75", linestyle=":", lw=0.8)
                axis.set(xticks=[0, *STEP_COUNTS], xlabel="Updates at the first scale")
            if column == 0:
                axis.set_ylabel(ylabel)
    for axis, title in zip(axes[0], ("Step-size sweep", "Step-count sweep", "First scale (sigma = 1.5, T = 200)")):
        axis.set_title(title)
    fig.savefig(output / "trajectories.pdf")
    fig.savefig(output / "trajectories.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", type=int, metavar="VIDEOS_PER_GROUP",
                        help="Run all five diagnostics on this many distinct videos per group")
    parser.add_argument("--lr", type=float, default=BASE_LR,
                        help="Base step size in the update from sample.py")
    parser.add_argument("--steps", type=int, default=BASE_STEPS, help="Updates per visited scale")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.lr) or min(args.lr, args.steps, args.batch_size) <= 0 or args.seed < 0:
        parser.error("lr, steps and batch size must be positive, and seed must be nonnegative")
    if args.diagnose is not None and args.diagnose <= 0:
        parser.error("--diagnose must be positive")
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.npu.set_device(args.device)
    groups = {"normal": [], "anomaly": []}
    with TRAIN_LIST.open(newline="") as handle:
        for row in csv.DictReader(handle):
            group = "normal" if row["label"] == "Normal" else "anomaly"
            groups[group].append((Path(row["path"]), row["label"]))
    if args.diagnose is not None:
        groups = {group: choose_videos(rows, args.diagnose, args.seed) for group, rows in groups.items()}
    models = {}
    for group, name in (("normal", "checkpoint_normal.pth"), ("anomaly", "checkpoint_anomaly_ucfFull.pth")):
        model = ncsn_trans(WIDTH, LENGTH, 4, 2, len(SIGMAS), args.device)
        checkpoint = torch.load(CHECKPOINTS / name, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        models[group] = model.to(args.device).eval()
    if args.diagnose is None:
        run_sampling(groups, models, args, args.lr, args.steps, output)
    else:
        output.mkdir()
        results = {}
        for lr, steps in CONFIGS:
            folder = output / f"T{steps}_lr{lr:g}"
            results[lr, steps] = run_sampling(groups, models, args, lr, steps, folder, trace=True)
        plot_trajectories(results, output)


if __name__ == "__main__":
    main()
