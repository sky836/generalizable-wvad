"""Add Gaussian noise to the source CLIP features used in Table V."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


REPO = Path(__file__).resolve().parents[3]
DATASETS = REPO.parent / "datasets"
SETTINGS = {
    "UCF-Full": ("UCF/full/ucf_CLIP_rgb.csv", "ucf/UCFClipFeatures", "ucf"),
    "UCF-Seen3": ("UCF/sample_ovd3_list/ucf_CLIP_rgb_ovd3.csv", "UCFClipFeatures/UCFClipFeatures", "ucf"),
    "XD-Full": ("XD/full/xd_CLIP_rgb.csv", "XD_Violence/XDTrainClipFeatures", "xd"),
    "XD-Seen3": ("XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv", "XD_Violence/XDTrainClipFeatures", "xd"),
    "MSAD-Full": ("MSAD/MSAD_CLIP_WS_Train_Crop10.csv", "MSAD/CLIP_features_pool_crop10", "msad"),
    "MSAD-Seen3": ("MSAD/sample_ovd3_list/MSAD_CLIP_WS_Train_Crop10_ovd3.csv", "MSAD/CLIP_features_pool_crop10", "msad"),
    "UBnormal": ("UBNormal/ub_CLIP_train.csv", "UBNormal/CLIP_L1_crop10", "ubnormal"),
}
COPIES = 10  # Match the existing MS-ALD training lists.


def source_rows(setting):
    manifest, old_root, _ = SETTINGS[setting]
    with (REPO / "list" / manifest).open(newline="") as handle:
        return [
            (Path(row["path"]).relative_to(DATASETS / old_root), row["label"])
            for row in csv.DictReader(handle)
        ]


def load_clip(path):
    clip = np.atleast_2d(np.load(path).squeeze())
    # Match the sampler's temporal pooling and save only valid frames.
    if len(clip) > 256:
        edges = np.linspace(0, len(clip), 257, dtype=np.int32)
        clip = np.stack([clip[start:end].mean(axis=0) for start, end in zip(edges, edges[1:])])
    return clip.astype(np.float32, copy=False)


def sample_setting(setting, rows, source_root, output_root, sigmas, seed):
    destination = output_root / setting
    if destination.exists():
        raise FileExistsError(destination)
    rng = np.random.default_rng([seed, list(SETTINGS).index(setting)])
    with TemporaryDirectory(prefix=".gaussian-", dir=output_root) as temporary:
        staging = Path(temporary) / setting
        staging.mkdir()
        with (staging / "train.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "label"])
            for relative_path, label in rows:
                clip = load_clip(source_root / relative_path)
                for copy_index, sigma in enumerate(sigmas):
                    relative_output = Path(f"sample_{copy_index:02d}") / relative_path
                    output = staging / relative_output
                    output.parent.mkdir(parents=True, exist_ok=True)
                    noise = rng.standard_normal(clip.shape, dtype=np.float32)
                    np.save(output, clip + sigma * noise)
                    writer.writerow([destination / relative_output, label])
        staging.rename(destination)
    print(f"{setting}: {len(rows) * len(sigmas)} samples -> {destination / 'train.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sigma", type=float, help="Use one fixed Gaussian standard deviation for all copies (default: the 10 MS-ALD starting scales)")
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--msad-root", type=Path, default=DATASETS / "MSAD/CLIP_features_pool_crop10")
    parser.add_argument("--ubnormal-root", type=Path, default=DATASETS / "UBNormal/CLIP_L1_crop10")
    args = parser.parse_args()
    if args.sigma is not None and (not np.isfinite(args.sigma) or args.sigma <= 0):
        parser.error("--sigma must be positive and finite")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    tag = "multiscale" if args.sigma is None else f"sigma_{args.sigma}"
    output_root = args.output_dir or DATASETS / "gaussian_samples" / f"{tag}_seed_{args.seed}"
    output_root = output_root.resolve()
    roots = {
        "ucf": DATASETS / "ucf/UCFClipFeatures",
        "xd": DATASETS / "xd/CLIP/XDTrainClipFeatures",
        "msad": args.msad_root,
        "ubnormal": args.ubnormal_root,
    }
    jobs = []
    errors = []
    for setting in dict.fromkeys(args.settings):
        dataset = SETTINGS[setting][2]
        root = roots[dataset]
        rows = source_rows(setting)
        missing = [path for path, _ in rows if not (root / path).is_file()]
        if missing:
            errors.append(f"{setting}: missing {len(missing)}/{len(rows)} source files, e.g. {root / missing[0]}")
        if (output_root / setting).exists():
            errors.append(f"{setting}: output already exists at {output_root / setting}")
        sigma_high = 1.0 if dataset == "msad" else 1.5
        sigmas = (
            np.geomspace(sigma_high, 0.01, COPIES)
            if args.sigma is None else [args.sigma] * COPIES
        )
        jobs.append((setting, rows, root, sigmas))
    if errors:
        parser.error("\n".join(errors))

    output_root.mkdir(parents=True, exist_ok=True)
    for setting, rows, root, sigmas in jobs:
        scales = ", ".join(f"{sigma:.8g}" for sigma in sigmas)
        print(f"{setting}: sampling {len(rows)} source features with sigmas [{scales}]", flush=True)
        sample_setting(setting, rows, root, output_root, sigmas, args.seed)


if __name__ == "__main__":
    main()
