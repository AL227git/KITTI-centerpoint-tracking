import sys, tempfile, unittest, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'scripts'))
import openpcdet_research_figures as r

class ResearchTest(unittest.TestCase):
    def test_bins(self):
        vals=np.array([0,5,6,15,16,50,51,100])
        self.assertEqual(r.bin_ids(vals,'points').tolist(),[0,0,1,1,2,2,3,3])
        self.assertEqual(r.bin_ids(vals,'points',True).tolist(),[0,-1,1,-1,2,-1,3,3])
    def test_ap_and_greedy(self):
        self.assertEqual(r.ap_metrics([(0.9,1),(0.8,1)],2)['AP'],1)
        self.assertEqual(r.ap_metrics([],0)['AP'],None)
        self.assertEqual(r.ap_metrics([(0.9,0),(0.8,1)],1)['AP'],.5)
        ious=np.array([[.9,.8],[.9,.8],[.1,.1]])
        self.assertEqual(r.greedy_match(ious,np.array(['Car']*3),np.array(['Car']*2),[0,1,2]),{0:0,1:1})
    def test_pipeline_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);(base/'training/velodyne').mkdir(parents=True);out=base/'figures';out.mkdir()
            infos={};pred={}
            # 3 clear classes, missed-object frame, false-positive frame, mixed-class frame
            sequences=[(['Car'],['Car']),(['Pedestrian'],['Pedestrian']),(['Cyclist'],['Cyclist']),(['Car','Car'],[]),(['Car'],['Car','Car','Car']),(['Car','Pedestrian','Cyclist'],['Car','Pedestrian','Cyclist'])]
            def boxes(n):return np.array([[10+5*i,0,0,4,2,2,0] for i in range(n)],dtype='float32').reshape(-1,7)
            for i,(g,p) in enumerate(sequences):
                s=str(i).zfill(6);gb=boxes(len(g));pb=boxes(len(p));infos[s]={'point_cloud':{'lidar_idx':s},'annos':{'name':np.array(g,dtype=str),'occluded':np.zeros(len(g),dtype=int),'index':np.arange(len(g)),'gt_boxes_lidar':gb}};pred[s]={'frame_id':s,'name':np.array(p,dtype=str),'score':np.full(len(p),.9),'boxes_lidar':pb}
                np.array([[10,0,0,.5],[15,0,0,.5]],dtype='float32').tofile(base/'training/velodyne'/f'{s}.bin')
            # Stub IoU to isolate diagnostic matching logic in this CPU-only test.
            def fake_iou(a,b):return (np.abs(a[:,None,0]-b[None,:,0])<.1).astype(float)
            rows,h,scenes=r.analyze(infos,pred,base,fake_iou,.2,progress=False)
            self.assertEqual(len(rows),36);self.assertEqual(len(h),4);self.assertEqual(len(scenes),6)
            self.assertEqual(scenes[3]['fn'],2);self.assertEqual(scenes[4]['fp'],2)
            select=r.select_scenes(scenes);self.assertEqual(len({x['sample_id'] for x in select}),len(select))
            # May leave no distinct multi-class candidate if selected earlier; never invent a case.
            for d in r.BINS:
                r.grouped_plot(rows,d,'AP',out/f'ap_by_{d}.png',False)
                r.grouped_plot(rows,d,'recall',out/f'recall_by_{d}.png',False)
            r.heading_plots(h,out)
            with (base/'kitti_infos_trainval.pkl').open('wb') as f:pickle.dump(list(infos.values()),f)
            r.dataset_plots(base,out,'trainval')
            chosen=select[0];s=chosen['sample_id'];r.scene_plot(chosen,infos[s],pred[s],base,fake_iou,.2,out/'scene.png')
            self.assertEqual(len(list(out.glob('*.png'))),11)

if __name__=='__main__':unittest.main()
