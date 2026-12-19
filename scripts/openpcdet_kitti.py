"""Project entry point: use OpenPCDet, not the original detector implementation.

Run from the project root (or anywhere with an absolute script path). Heavy
dependencies are imported only in the OpenPCDet subprocess.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

# Support both direct scripts/ invocation and imports in test suites.
try:
    from .openpcdet_ap40 import write_from_log
except ImportError:
    from openpcdet_ap40 import write_from_log

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/openpcdet/centerpoint_kitti_project.yaml"
SPLITS = CONFIG.parent / "splits"
CFG_REL = Path("cfgs/kitti_models/centerpoint_kitti_project.yaml")
DATA_REL = Path("data/kitti_centerpoint_project")
OUT_REL = Path("output/kitti_models/centerpoint_kitti_project")
CLASS_NAMES = ("Car", "Pedestrian", "Cyclist")
FRAME_RE = re.compile(r"[0-9]{6}")
TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

# Delegate to the upstream dataset preparation API with a separate staging
# directory. Its command-line entry point hardcodes OpenPCDet/data/kitti.
PREPARE_CODE = """
import sys
from pathlib import Path
import yaml
from easydict import EasyDict
from pcdet.datasets.kitti.kitti_dataset import create_kitti_infos
cfg = EasyDict(yaml.safe_load(Path(sys.argv[1]).read_text()))
data = Path(sys.argv[2])
create_kitti_infos(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
                   data_path=data, save_path=data, workers=int(sys.argv[3]))
"""

CHECK_CODE = """
import torch
import spconv.pytorch as spconv
from pcdet.models import build_network
from pcdet.ops.iou3d_nms import iou3d_nms_utils
from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
from pcdet.datasets.kitti import kitti_dataset
assert torch.cuda.is_available(), 'CUDA GPU unavailable in this Python environment'
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('GPU:', torch.cuda.get_device_name(0), 'capability:', torch.cuda.get_device_capability(0))
f = torch.randn(4, 4, device='cuda', requires_grad=True)
i = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]],
                 dtype=torch.int32, device='cuda')
x = spconv.SparseConvTensor(f, i, [4, 4, 4], 1)
m = spconv.SubMConv3d(4, 8, 3, padding=1, bias=False).cuda()
m(x).features.square().mean().backward()
assert f.grad is not None and torch.isfinite(f.grad).all()
boxes = torch.tensor([[1, 1, 0, 2, 2, 2, 0], [1, 1, 0, 2, 2, 2, 0]],
                     dtype=torch.float32, device='cuda')
scores = torch.tensor([0.9, 0.8], device='cuda')
kept, _ = iou3d_nms_utils.nms_gpu(boxes, scores, 0.2)
assert kept.numel() == 1
torch.cuda.synchronize()
print('OpenPCDet imports, sparse-convolution forward/backward, CUDA NMS: OK')
"""


# Single-frame headless inference with the same KITTI data processing and
# trained detector used by tools/test.py. The prediction writer is upstream.
INFER_CODE = """
import pickle
import sys
from pathlib import Path
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets.kitti.kitti_dataset import KittiDataset
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

cfg_file, data_dir, ckpt, split, sid, destination = sys.argv[1:]
cfg_from_yaml_file(cfg_file, cfg)
cfg.DATA_CONFIG.DATA_SPLIT.test = split
cfg.DATA_CONFIG.INFO_PATH.test = [f'kitti_infos_{split}.pkl']
logger = common_utils.create_logger()
dataset = KittiDataset(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
                       training=False, root_path=Path(data_dir), logger=logger)
matches = [i for i, info in enumerate(dataset.kitti_infos)
           if str(info['point_cloud']['lidar_idx']) == sid]
if len(matches) != 1:
    raise ValueError(f'Frame {sid} is not uniquely present in {split}')
assert torch.cuda.is_available(), 'CUDA unavailable'
model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
model.load_params_from_file(filename=ckpt, logger=logger, to_cpu=True)
model.cuda().eval()
batch = dataset.collate_batch([dataset[matches[0]]])
with torch.no_grad():
    load_data_to_gpu(batch)
    pred_dicts, _ = model(batch)
output = Path(destination)
output.mkdir(parents=True, exist_ok=True)
annos = dataset.generate_prediction_dicts(batch, pred_dicts, cfg.CLASS_NAMES, output_path=output)
with (output / 'result.pkl').open('wb') as f:
    pickle.dump(annos, f)
print(f'Frame {sid}: {len(annos[0]["name"])} detections, saved in {output}')
"""


def read_ids(path: Path) -> list[str]:
    ids = path.read_text().splitlines()
    if any(not FRAME_RE.fullmatch(s) for s in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Invalid or duplicate six-digit frame IDs: {path}")
    return ids


def baseline_splits() -> tuple[list[str], list[str]]:
    train, val = read_ids(SPLITS / "train.txt"), read_ids(SPLITS / "val.txt")
    if not train or not val or set(train) & set(val):
        raise ValueError("Train/validation splits must be nonempty and disjoint.")
    return train, val


def frames(folder: Path, labeled: bool) -> list[str]:
    required = {"velodyne": ".bin", "calib": ".txt", "image_2": ".png"}
    if labeled:
        required["label_2"] = ".txt"
    for subdir in required:
        if not (folder / subdir).is_dir():
            raise FileNotFoundError(f"Missing KITTI folder: {folder / subdir}")
    ids = sorted(p.stem for p in (folder / "velodyne").glob("*.bin"))
    if not ids or any(not FRAME_RE.fullmatch(s) for s in ids):
        raise ValueError(f"No valid six-digit KITTI point clouds in {folder}")
    for sid in ids:
        for subdir, suffix in required.items():
            path = folder / subdir / (sid + suffix)
            if not path.is_file():
                raise FileNotFoundError(f"Missing KITTI file: {path}")
    return ids


def ensure_repo(repo: Path) -> None:
    for name in ("pcdet/__init__.py", "tools/train.py", "tools/test.py"):
        if not (repo / name).is_file():
            raise FileNotFoundError(
                f"Invalid OpenPCDet checkout: {repo}. Clone open-mmlab/OpenPCDet there."
            )


def run(repo: Path, args: list[str]) -> None:
    cmd = [sys.executable, *args]
    # Use the requested checkout, not a different pcdet on PYTHONPATH.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo), env.get("PYTHONPATH")]))
    print("+", shlex.join(cmd), f"(cwd={repo / 'tools'})", flush=True)
    subprocess.run(cmd, cwd=repo / "tools", env=env, check=True)


def write_ids(path: Path, ids: list[str]) -> None:
    path.write_text("".join(f"{sid}\n" for sid in ids))


def link_dir(path: Path, target: Path) -> None:
    if path.is_symlink():
        if path.resolve() == target.resolve():
            return
        raise ValueError(f"{path} already links somewhere else; use a fresh staging directory.")
    if path.exists():
        raise ValueError(f"Refusing to overwrite existing directory: {path}")
    path.symlink_to(target.resolve(), target_is_directory=True)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(repo: Path, data_root: Path, test_ids: list[str]) -> dict:
    return {
        "source": str(data_root),
        "config_sha256": digest(CONFIG),
        "train_sha256": digest(SPLITS / "train.txt"),
        "val_sha256": digest(SPLITS / "val.txt"),
        "test_count": len(test_ids),
        "test_sha256": hashlib.sha256("".join(f"{sid}\n" for sid in test_ids).encode()).hexdigest(),
    }


def verify_prepared(repo: Path, require_test: bool = False) -> dict:
    data = repo / DATA_REL
    marker = data / "prepared.json"
    if not marker.is_file():
        raise FileNotFoundError("No completed preparation. Run the prepare command first.")
    meta = json.loads(marker.read_text())
    train, val = baseline_splits()
    test_ids = read_ids(data / "ImageSets/test.txt")
    if meta != manifest(repo, Path(meta["source"]), test_ids):
        raise ValueError("Configuration or split has changed. Re-run prepare --rebuild.")
    if (repo / "tools" / CFG_REL).read_bytes() != CONFIG.read_bytes():
        raise ValueError("Installed OpenPCDet configuration differs. Re-run prepare --rebuild.")
    if read_ids(data / "ImageSets/train.txt") != train or read_ids(data / "ImageSets/val.txt") != val:
        raise ValueError("Prepared train/val IDs differ from the fixed split.")
    if not (data / "training").is_dir() or (data / "training").resolve() != (Path(meta["source"]) / "training").resolve():
        raise ValueError("Training data symlink is missing or has changed.")
    if require_test and (not test_ids or not (data / "testing").is_dir()
                         or (data / "testing").resolve() != (Path(meta["source"]) / "testing").resolve()):
        raise ValueError("No prepared official test data. Add testing/ and re-run prepare --rebuild.")
    for name in ("kitti_infos_train.pkl", "kitti_infos_val.pkl", "kitti_infos_test.pkl",
                 "kitti_dbinfos_train.pkl"):
        if not (data / name).is_file() or (data / name).stat().st_size == 0:
            raise FileNotFoundError(f"Incomplete OpenPCDet data preparation: {data / name}")
    if not (data / "gt_database").is_dir():
        raise FileNotFoundError(f"Missing training ground-truth database: {data / 'gt_database'}")
    return meta


def prepare(repo: Path, root: Path, workers: int, rebuild: bool) -> None:
    train, val = baseline_splits()
    actual = frames(root / "training", labeled=True)
    expected = set(train) | set(val)
    if set(actual) != expected:
        missing = sorted(expected - set(actual))
        extra = sorted(set(actual) - expected)
        raise ValueError(f"Training data does not match the saved split: "
                         f"{len(missing)} missing IDs {missing[:5]}, "
                         f"{len(extra)} extra IDs {extra[:5]}.")
    testing = root / "testing"
    test = frames(testing, labeled=False) if testing.exists() else []
    data = repo / DATA_REL
    data.mkdir(parents=True, exist_ok=True)
    if data.is_symlink():
        raise ValueError(f"Refusing to stage metadata in a symlinked root: {data}")
    marker = data / "prepared.json"
    metadata = manifest(repo, root, test)
    if marker.exists() and not rebuild:
        if json.loads(marker.read_text()) != metadata:
            raise ValueError("Prepared source/config changed; run prepare --rebuild.")
        verify_prepared(repo)
        print("Already prepared. Use --rebuild to regenerate metadata.")
        return
    link_dir(data / "training", root / "training")
    if testing.exists():
        link_dir(data / "testing", testing)
    elif (data / "testing").exists() or (data / "testing").is_symlink():
        raise ValueError("Staged testing data already exists but source testing/ is absent.")
    image_sets = data / "ImageSets"
    image_sets.mkdir(exist_ok=True)
    for split, ids in (("train", train), ("val", val), ("trainval", train + val), ("test", test)):
        write_ids(image_sets / f"{split}.txt", ids)
    target = repo / "tools" / CFG_REL
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CONFIG, target)
    marker.unlink(missing_ok=True)
    print(f"Train: {len(train)}, validation: {len(val)}, official test: {len(test)}")
    run(repo, ["-c", PREPARE_CODE, str(target), str(data), str(workers)])
    # Record completion only after upstream successfully generated metadata.
    marker.write_text(json.dumps(metadata, indent=2) + "\n")
    try:
        verify_prepared(repo, require_test=bool(test))
    except Exception:
        marker.unlink(missing_ok=True)
        raise
    print(f"Prepared OpenPCDet KITTI data: {data}")


def run_dir(repo: Path, tag: str) -> Path:
    return repo / OUT_REL / tag


def require_checkpoint(path: Path) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if path.suffix != ".pth":
        raise ValueError("Use a native OpenPCDet .pth checkpoint, not the original project's .pt.")
    return path


def train(repo: Path, args: argparse.Namespace) -> None:
    verify_prepared(repo)
    directory = run_dir(repo, args.tag)
    if args.ckpt is None and any((directory / "ckpt").glob("*.pth")):
        raise ValueError("This run already contains checkpoints. Use --ckpt to resume "
                         "or choose a new --tag.")
    interval = min(args.ckpt_interval, args.epochs)
    if args.epochs % interval:
        raise ValueError("--ckpt-interval must divide --epochs to guarantee a final checkpoint.")
    cmd = ["train.py", "--cfg_file", CFG_REL.as_posix(), "--extra_tag", args.tag,
           "--batch_size", str(args.batch_size), "--epochs", str(args.epochs),
           "--workers", str(args.workers), "--fix_random_seed",
           "--ckpt_save_interval", str(interval), "--max_ckpt_save_num", str(args.keep),
           "--num_epochs_to_eval", "1"]
    if args.amp:
        if "--use_amp" not in (repo / "tools/train.py").read_text(errors="replace"):
            raise ValueError("This OpenPCDet checkout does not advertise --use_amp. "
                             "Use FP32 or a compatible upstream checkout.")
        cmd += ["--use_amp"]
    if args.ckpt is not None:
        ckpt = require_checkpoint(args.ckpt)
        if ckpt.parent != (directory / "ckpt").resolve():
            raise ValueError("Resume checkpoint must belong to the chosen --tag's ckpt directory.")
        cmd += ["--ckpt", str(ckpt)]
    # Use official cfg override syntax instead of changing the prepared YAML.
    overrides = ["MODEL.DENSE_HEAD.POST_PROCESSING.SCORE_THRESH", str(args.score_threshold)]
    if args.lr is not None:
        overrides += ["OPTIMIZATION.LR", str(args.lr)]
    cmd += ["--set", *overrides]
    # Record optimization choices so resume cannot silently restart OneCycle at
    # a different peak LR/total schedule. Old runs without the marker are allowed.
    options_path = directory / "training_options.json"
    options = {"epochs": args.epochs, "batch_size": args.batch_size,
               "lr_override": args.lr, "amp": args.amp, "score_threshold": args.score_threshold,
               "config_sha256": digest(CONFIG)}
    if args.ckpt is not None and options_path.exists():
        if json.loads(options_path.read_text()) != options:
            raise ValueError("Resume flags/config differ from the recorded experiment. "
                             "Use the original --epochs, --batch-size, --lr, --amp and "
                             "--score-threshold flags or start a fresh tag.")
    directory.mkdir(parents=True, exist_ok=True)
    options_path.write_text(json.dumps(options, indent=2) + "\n")
    run(repo, cmd)
    print(f"Checkpoints: {directory / 'ckpt'}")


def test(repo: Path, args: argparse.Namespace) -> None:
    verify_prepared(repo, require_test=args.split == "test")
    ckpt = require_checkpoint(args.ckpt)
    cmd = ["test.py", "--cfg_file", CFG_REL.as_posix(), "--extra_tag", args.tag,
           "--ckpt", str(ckpt), "--batch_size", str(args.batch_size),
           "--workers", str(args.workers), "--eval_tag", args.eval_tag]
    save_text = not args.no_text or args.split == "test"
    if save_text:
        cmd += ["--save_to_file"]
    overrides = ["MODEL.DENSE_HEAD.POST_PROCESSING.SCORE_THRESH", str(args.score_threshold)]
    if args.split == "test":
        overrides += ["DATA_CONFIG.DATA_SPLIT.test", "test",
                      "DATA_CONFIG.INFO_PATH.test", "[kitti_infos_test.pkl]"]
    cmd += ["--set", *overrides]
    # OpenPCDet derives its epoch folder from the final number in --ckpt.
    digits = re.findall(r"\d+", str(ckpt))
    epoch = digits[-1] if digits else "no_number"
    result = run_dir(repo, args.tag) / "eval" / f"epoch_{epoch}" / args.split / args.eval_tag
    if result.exists():
        raise ValueError(f"Evaluation already exists: {result}; select a new --eval-tag.")
    run(repo, cmd)
    if not (result / "result.pkl").is_file():
        raise FileNotFoundError(f"Expected OpenPCDet detection result missing: {result / 'result.pkl'}")
    print(f"OpenPCDet result: {result / 'result.pkl'}")
    if save_text:
        print(f"Official KITTI-format predictions: {result / 'final_result/data'}")
    if args.split == "test":
        print("Official test labels are private; this exports predictions, not local AP.")
    else:
        logs = sorted(result.glob("log_eval_*.txt"), key=lambda p: p.stat().st_mtime)
        if not logs:
            raise FileNotFoundError(f"Missing official evaluation log in {result}")
        write_from_log(logs[-1], result, checkpoint=str(ckpt),
                       score_threshold=args.score_threshold)
        print("See official AP_R40 CSV/JSON; full upstream metrics are in the log.")


def select(repo: Path, args: argparse.Namespace) -> None:
    """Evaluate saved checkpoints on the fixed val split; use moderate 3D mAP_R40."""
    verify_prepared(repo)
    ckpt_dir = run_dir(repo, args.tag) / "ckpt"
    ckpts = {}
    for path in ckpt_dir.glob("checkpoint_epoch_*.pth"):
        match = re.fullmatch(r"checkpoint_epoch_(\d+)\.pth", path.name)
        if match:
            ckpts[int(match.group(1))] = path.resolve()
    if not ckpts:
        raise FileNotFoundError(f"No native epoch checkpoints in {ckpt_dir}")
    epochs = sorted(ckpts) if args.epochs is None else sorted(set(args.epochs))
    missing = set(epochs) - set(ckpts)
    if missing:
        raise ValueError(f"Requested epoch checkpoints are missing: {sorted(missing)}")
    destination = run_dir(repo, args.tag) / "ap40_selection" / args.eval_tag
    if destination.exists():
        raise ValueError(f"Selection directory exists: {destination}; choose a new --eval-tag")
    print(f"Selecting on validation epochs: {epochs}")
    run(repo, [str(ROOT / "scripts/openpcdet_ap40.py"),
               "--config", str(repo / "tools" / CFG_REL),
               "--output", str(destination),
               "--batch-size", str(args.batch_size), "--workers", str(args.workers),
               "--score-threshold", str(args.score_threshold),
               "--expected-frames", str(len(baseline_splits()[1])),
               "--checkpoints", *(str(ckpts[e]) for e in epochs)])
    if not (destination / "best_checkpoint.txt").is_file():
        raise FileNotFoundError("Checkpoint sweep did not finish. Inspect selection.log.")
    print(f"Checkpoint selection results: {destination / 'best_checkpoint.txt'}")



def infer(repo: Path, args: argparse.Namespace) -> None:
    verify_prepared(repo, require_test=args.split == "test")
    if not FRAME_RE.fullmatch(args.sample_id):
        raise ValueError("Use a six-digit KITTI frame ID (e.g. 006002).")
    data = repo / DATA_REL
    if args.sample_id not in read_ids(data / "ImageSets" / f"{args.split}.txt"):
        raise ValueError(f"Frame {args.sample_id} is not in split {args.split}.")
    ckpt = require_checkpoint(args.ckpt)
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output is not empty: {output}; choose a new directory.")
    run(repo, ["-c", INFER_CODE, str(repo / "tools" / CFG_REL), str(data),
               str(ckpt), args.split, args.sample_id, str(output)])
    if not (output / "result.pkl").is_file() or not (output / f"{args.sample_id}.txt").is_file():
        raise FileNotFoundError(f"Expected OpenPCDet single-frame output missing: {output}")



def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def nonnegative(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return n


def probability(value: str) -> float:
    n = float(value)
    if not math.isfinite(n) or not 0 < n <= 1:
        raise argparse.ArgumentTypeError("must be finite and in (0, 1]")
    return n


def learning_rate(value: str) -> float:
    n = float(value)
    if not math.isfinite(n) or not 0 < n < 1:
        raise argparse.ArgumentTypeError("learning rate must be finite and in (0, 1)")
    return n



def tag(value: str) -> str:
    if not TAG_RE.fullmatch(value):
        raise argparse.ArgumentTypeError("use a single safe name (letters, digits, _, -, .)")
    return value


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pcdet", type=Path, default=ROOT / "OpenPCDet",
                   help="OpenPCDet checkout (default: project/OpenPCDet). Give before command.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="verify CUDA and OpenPCDet extensions")
    prep = sub.add_parser("prepare", help="stage data and create upstream KITTI infos/GT database")
    prep.add_argument("--root", type=Path, default=ROOT / "data/kitti")
    prep.add_argument("--workers", type=positive, default=4)
    prep.add_argument("--rebuild", action="store_true")
    for name in ("train", "test"):
        cmd = sub.add_parser(name, help=f"run upstream tools/{name}.py")
        cmd.add_argument("--tag", type=tag, default="centerpoint_kitti")
        cmd.add_argument("--batch-size", type=positive, default=1)
        cmd.add_argument("--workers", type=nonnegative, default=4)
        cmd.add_argument("--score-threshold", type=probability, default=0.01,
                         help="native detector cutoff before AP calculation (default 0.01)")
        cmd.add_argument("--ckpt", type=Path, required=name == "test")
        if name == "train":
            cmd.add_argument("--epochs", type=positive, default=30)
            cmd.add_argument("--keep", type=positive, default=30, help="max saved checkpoints")
            cmd.add_argument("--ckpt-interval", type=positive, default=5,
                             help="save every N epochs (default 5; 1 for one-epoch smoke)")
            cmd.add_argument("--amp", action="store_true",
                             help="native OpenPCDet mixed-precision training (opt-in)")
            cmd.add_argument("--lr", type=learning_rate, help="peak OneCycle LR override")
        else:
            cmd.add_argument("--split", choices=["val", "test"], default="val")
            cmd.add_argument("--eval-tag", type=tag, default="official")
            cmd.add_argument("--no-text", action="store_true",
                             help="val only: omit per-frame text output, retain result.pkl")
    selection = sub.add_parser("select", help="select best checkpoint by official validation 3D mAP_R40")
    selection.add_argument("--tag", type=tag, default="centerpoint_kitti")
    selection.add_argument("--eval-tag", type=tag, default="ap40")
    selection.add_argument("--epochs", type=positive, nargs="+",
                           help="specific saved epochs; default: all available")
    selection.add_argument("--batch-size", type=positive, default=1)
    selection.add_argument("--workers", type=nonnegative, default=4)
    selection.add_argument("--score-threshold", type=probability, default=0.01)
    single = sub.add_parser("infer", help="run native OpenPCDet inference on one frame")
    single.add_argument("--ckpt", type=Path, required=True)
    single.add_argument("--split", choices=["val", "test"], default="val")
    single.add_argument("--sample-id", required=True, help="six-digit frame ID")
    single.add_argument("--output", type=Path, default=ROOT / "results/openpcdet/single_frame")
    return p


def main() -> None:
    p = parser()
    args = p.parse_args()
    repo = args.pcdet.expanduser().resolve()
    try:
        ensure_repo(repo)
        if args.command == "check":
            run(repo, ["-c", CHECK_CODE])
        elif args.command == "prepare":
            prepare(repo, args.root.expanduser().resolve(), args.workers, args.rebuild)
        elif args.command == "train":
            train(repo, args)
        elif args.command == "test":
            test(repo, args)
        elif args.command == "select":
            select(repo, args)
        elif args.command == "infer":
            infer(repo, args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
