import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('history', Path(__file__).parent / 'scripts/openpcdet_epoch_history.py')
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)

class HistoryTest(unittest.TestCase):
    def test_logs_validation_and_output(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / 'ckpt').mkdir()
            (run / 'ckpt/checkpoint_epoch_2.pth').touch()
            (run / 'log_train_test.txt').write_text('''INFO Train:    1/3 (33%) [  0/2992 (  0%)] Loss: 41.0 (41.0) LR: 1.000e-04
INFO Train:    1/3 (33%) [2991/2992 (100%)] Loss: 7.057 (11.1) LR: 1.076e-08 Time cost: 12:50/00:00 [12:51/00:00] Acc_iter 2992 Data time: 0.04(0.05) Forward time: 0.17(0.21) Batch time: 0.21(0.26)
INFO Train:    2/3 (67%) [2991/2992 (100%)] Loss: 5.0 (6.5) LR: 1.000e-04 Time cost: 11:50/00:00 [12:51/00:00] Acc_iter 5984
INFO Train:    3/3 (100%) [  0/2992 (  0%)] Loss: 6.0 (6.0) LR: 1.000e-04
''')
            e = run / 'eval/epoch_2/val/tag'
            e.mkdir(parents=True)
            (e / 'log_eval_test.txt').write_text('''INFO *************** Performance of EPOCH 2 *****************
INFO Generate label finished(sec_per_example: 0.0515 second).
INFO recall_rcnn_0.7: 0.747995
INFO Average predicted number of objects(1497 samples): 111.068
Car AP@0.70, 0.70, 0.70:
3d AP: 1, 2, 3
Car AP_R40@0.70, 0.70, 0.70:
bbox AP: 90, 80, 70
3d AP: 85, 75, 65
Car AP_R40@0.70, 0.50, 0.50:
3d AP: 99, 99, 99
Pedestrian AP_R40@0.50, 0.50, 0.50:
3d AP: 50, 40, 30
Cyclist AP_R40@0.50, 0.50, 0.50:
3d AP: 70, 65, 60
''')
            rows = history.summarize(run, 2, False)
            self.assertEqual([r['epoch'] for r in rows], [1,2])
            self.assertEqual(rows[0]['train_loss_mean'], 11.1)
            self.assertEqual(rows[0]['train_seconds'], 770)
            self.assertEqual(rows[0]['batch_seconds_mean'], .26)
            self.assertEqual(rows[1]['val_car_3d_r40_moderate'], 75)
            self.assertEqual(rows[1]['val_map3d_r40_moderate'], 60)
            self.assertEqual(rows[1]['val_recall_0.7'], .747995)
            self.assertTrue(rows[1]['checkpoint_saved'])
            self.assertNotIn('val_map3d_r40_moderate', rows[0])
            history.save(run, rows)
            self.assertEqual(len(json.loads((run/'history/epoch_history.json').read_text())['epochs']), 2)
            self.assertTrue((run/'history/epoch_history.csv').is_file())

    def test_nonfinite_loss(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p/'log_train_test.txt').write_text('Train: 1/1 [0/1] Loss: nan (inf) LR: 0.001 Acc_iter 1\n')
            rows = history.summarize(p, 2, False)
            self.assertIsNone(rows[0]['train_loss_mean'])
            history.save(p, rows)

if __name__ == '__main__':
    unittest.main()
