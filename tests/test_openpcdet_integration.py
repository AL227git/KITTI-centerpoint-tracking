"""CPU-only integration checks; no CUDA/OpenPCDet dependency for these tests."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from scripts import openpcdet_kitti as cli
from scripts.openpcdet_analysis import convert, export_text
from scripts.openpcdet_ap40 import parse_log, summarize, write_report, best_report


class ConfigTests(unittest.TestCase):
    def test_fixed_split(self):
        train, val = cli.baseline_splits()
        self.assertEqual((len(train), len(val)), (5984, 1497))
        self.assertEqual(len(set(train + val)), 7481)
        self.assertEqual(val[:3], ["006002", "005939", "000580"])

    def test_model_contract(self):
        cfg = yaml.safe_load(cli.CONFIG.read_text())
        model = cfg["MODEL"]
        self.assertEqual(model["NAME"], "CenterPoint")
        self.assertEqual(cfg["DATA_CONFIG"]["DATASET"], "KittiDataset")
        self.assertEqual(model["POST_PROCESSING"]["EVAL_METRIC"], "kitti")
        self.assertEqual(cfg["CLASS_NAMES"], list(cli.CLASS_NAMES))
        head = model["DENSE_HEAD"]
        self.assertEqual(sum(head["CLASS_NAMES_EACH_HEAD"], []), list(cli.CLASS_NAMES))
        separate = head["SEPARATE_HEAD_CFG"]
        num_codes = sum(separate["HEAD_DICT"][x]["out_channels"] for x in separate["HEAD_ORDER"])
        self.assertEqual(num_codes, 8)  # seven box parameters, yaw encoded as cos/sin
        self.assertEqual(len(head["LOSS_CONFIG"]["LOSS_WEIGHTS"]["code_weights"]), num_codes)
        self.assertNotIn("vel", separate["HEAD_ORDER"])
        pc_range = cfg["DATA_CONFIG"]["POINT_CLOUD_RANGE"]
        processor = cfg["DATA_CONFIG"]["DATA_PROCESSOR"][-1]
        grid = np.round((np.array(pc_range[3:]) - pc_range[:3]) / processor["VOXEL_SIZE"]).astype(int)
        np.testing.assert_array_equal(grid, [1408, 1600, 40])
        self.assertEqual(head["TARGET_ASSIGNER_CONFIG"]["FEATURE_MAP_STRIDE"], 8)
        self.assertEqual(model["MAP_TO_BEV"]["NUM_BEV_FEATURES"], 256)
        self.assertFalse(cfg["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"][0]["USE_ROAD_PLANE"])


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.annos = [
            {"frame_id": "000001", "name": np.array(["Cyclist", "Car"]),
             "score": np.array([.4, .9]),
             "boxes_lidar": np.array([[10, 2, -.5, 1.8, .6, 1.7, .7],
                                      [20, 1, -.6, 4, 1.8, 1.5, -1.]])},
            {"frame_id": "000002", "name": np.array([]), "score": np.array([]),
             "boxes_lidar": np.zeros((0, 7))},
        ]

    def test_preserve_box_order_and_class(self):
        result = convert(self.annos)
        self.assertEqual(result["000001"][0], [10, 2, -.5, 1.8, .6, 1.7, .7, .4, 2])
        self.assertEqual(result["000001"][1][-1], 0)
        self.assertEqual(result["000002"], [])
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            export_text(result, directory)
            line = (directory / "000001.txt").read_text().splitlines()[0].split()
            self.assertEqual(len(line), 9)
            self.assertEqual(line[0], "Cyclist")
            self.assertAlmostEqual(float(line[1]), .4)
            self.assertEqual((directory / "000002.txt").read_text(), "")
            with self.assertRaises(ValueError):
                export_text(result, directory)

    def test_reject_duplicate_frame_and_wrong_shape(self):
        with self.assertRaises(ValueError):
            convert(self.annos + [self.annos[0]])
        self.annos[0]["boxes_lidar"] = np.zeros((2, 9))
        with self.assertRaises(ValueError):
            convert(self.annos)


class WrapperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.repo = self.base / "OpenPCDet"
        self.root = self.base / "kitti"
        self.splits = self.base / "splits"
        self.splits.mkdir()
        for n, v in (("train", ["000001"]), ("val", ["000002"])):
            cli.write_ids(self.splits / f"{n}.txt", v)
        for name in ("pcdet/__init__.py", "tools/train.py", "tools/test.py"):
            file = self.repo / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        for split, ids in (("training", ["000001", "000002"]), ("testing", ["000003"])):
            for folder, suffix in [("velodyne", ".bin"), ("calib", ".txt"), ("image_2", ".png"),
                                   *(([("label_2", ".txt")]) if split == "training" else [])]:
                directory = self.root / split / folder
                directory.mkdir(parents=True, exist_ok=True)
                for i in ids:
                    (directory / (i + suffix)).touch()
        self.patch = patch.object(cli, "SPLITS", self.splits)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def fake_prepare(self, repo, command):
        self.assertEqual(repo, self.repo)
        self.assertIn("create_kitti_infos", command[1])
        data = repo / cli.DATA_REL
        for n in ("kitti_infos_train.pkl", "kitti_infos_val.pkl", "kitti_infos_test.pkl",
                  "kitti_dbinfos_train.pkl"):
            (data / n).write_bytes(b"fake metadata")
        (data / "gt_database").mkdir(exist_ok=True)

    def test_prepare_stage_train_test(self):
        with patch.object(cli, "run", side_effect=self.fake_prepare) as mocked:
            cli.prepare(self.repo, self.root, 2, False)
            cli.verify_prepared(self.repo, require_test=True)
            cli.prepare(self.repo, self.root, 2, False)
            self.assertEqual(mocked.call_count, 1)
        data = self.repo / cli.DATA_REL
        self.assertEqual((data / "training").resolve(), self.root / "training")
        self.assertEqual(cli.read_ids(data / "ImageSets/test.txt"), ["000003"])
        self.assertFalse((self.root / "ImageSets").exists())
        with patch.object(cli, "run") as mocked:
            cli.train(self.repo, cli.parser().parse_args(["train", "--tag", "run", "--lr", "0.0015"]))
            cmd = mocked.call_args.args[1]
            self.assertEqual(cmd[0], "train.py")
            self.assertEqual(cmd[cmd.index("--cfg_file") + 1], cli.CFG_REL.as_posix())
            self.assertEqual(cmd[cmd.index("--workers") + 1], "4")
            self.assertEqual(cmd[cmd.index("--ckpt_save_interval") + 1], "5")
            self.assertEqual(cmd[cmd.index("OPTIMIZATION.LR") + 1], "0.0015")
            self.assertNotIn("--use_amp", cmd)
        ckpt = cli.run_dir(self.repo, "run") / "ckpt/checkpoint_epoch_30.pth"
        ckpt.parent.mkdir(parents=True)
        ckpt.touch()
        def fake_test(repo, command):
            self.assertEqual(command[0], "test.py")
            self.assertIn("--save_to_file", command)
            self.assertEqual(command[-4:], ["DATA_CONFIG.DATA_SPLIT.test", "test",
                                           "DATA_CONFIG.INFO_PATH.test", "[kitti_infos_test.pkl]"])
            result = cli.run_dir(repo, "run") / "eval/epoch_30/test/official"
            result.mkdir(parents=True)
            (result / "result.pkl").touch()
        with patch.object(cli, "run", side_effect=fake_test):
            cli.test(self.repo, cli.parser().parse_args(["test", "--tag", "run", "--split", "test", "--ckpt", str(ckpt)]))

    def test_sweep_delegates_only_requested_validation_checkpoints(self):
        with patch.object(cli, "run", side_effect=self.fake_prepare):
            cli.prepare(self.repo, self.root, 2, False)
        directory = cli.run_dir(self.repo, "run") / "ckpt"
        directory.mkdir(parents=True)
        for epoch in (5, 10, 15):
            (directory / f"checkpoint_epoch_{epoch}.pth").touch()
        def fake_sweep(repo, cmd):
            self.assertEqual(repo, self.repo)
            self.assertEqual(Path(cmd[0]).name, "openpcdet_ap40.py")
            self.assertEqual(cmd[cmd.index("--workers") + 1], "4")
            self.assertEqual([Path(x).name for x in cmd[cmd.index("--checkpoints") + 1:]],
                             ["checkpoint_epoch_5.pth", "checkpoint_epoch_15.pth"])
            out = Path(cmd[cmd.index("--output") + 1])
            out.mkdir(parents=True)
            (out / "best_checkpoint.txt").write_text("checkpoint_epoch_5.pth")
        with patch.object(cli, "run", side_effect=fake_sweep):
            cli.select(self.repo, cli.parser().parse_args(["select", "--tag", "run",
                                                           "--epochs", "15", "5"]))
        with self.assertRaises(ValueError):
            cli.select(self.repo, cli.parser().parse_args(["select", "--tag", "run",
                                                           "--epochs", "999"]))

    def test_missing_dataset_metadata_rejected(self):
        (self.root / "training/image_2/000001.png").unlink()
        with self.assertRaises(FileNotFoundError):
            cli.prepare(self.repo, self.root, 1, False)


class AP40Tests(unittest.TestCase):
    def test_strict_log_only_percent_and_macro(self):
        # Synthetic values, never actual model scores.
        chunks = []
        for name, iou, moderate in (("Car", 0.7, 70), ("Pedestrian", 0.5, 40), ("Cyclist", 0.5, 50)):
            for label, overlap, value in (
                ("AP", f"{iou:.2f}, {iou:.2f}, {iou:.2f}", 99),
                ("AP_R40", f"{iou:.2f}, {iou:.2f}, {iou:.2f}", moderate),
                ("AP_R40", f"{iou:.2f}, 0.25, 0.25", 98),
            ):
                chunks.append(f"{name} {label}@{overlap}:")
                for metric in ("bbox", "bev", "3d", "aos"):
                    chunks.append(f"{metric} AP:{value+0.0:.4f}, {value:.4f}, {value-5:.4f}")
        native = parse_log("\n".join(chunks))
        report = summarize(native)
        self.assertEqual(report["per_class"]["3d"]["Car"]["moderate"], 70)
        self.assertAlmostEqual(report["selection_score"], 160 / 3)
        self.assertEqual(report["unit"], "percent")
        with TemporaryDirectory() as tmp:
            report = write_report(native, Path(tmp), epoch=10)
            self.assertTrue((Path(tmp) / "metrics_ap40.csv").is_file())
            self.assertTrue((Path(tmp) / "metrics_ap40.json").is_file())

    def test_missing_metrics_and_best_epoch_tie(self):
        with self.assertRaises(ValueError):
            summarize({"Car_3d/moderate_R40": 50})
        reports = [{"epoch": 5, "selection_score": 40},
                   {"epoch": 10, "selection_score": 40},
                   {"epoch": 15, "selection_score": 39}]
        self.assertEqual(best_report(reports)["epoch"], 5)


if __name__ == "__main__":
    unittest.main()
