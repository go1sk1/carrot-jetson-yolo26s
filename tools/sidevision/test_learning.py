import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from .runtime import configure_runtime
configure_runtime()
import cv2
import numpy as np

from .learning_events import CandidateRules,EventRecorder,event_archive,read_event
from .event_inbox import import_event
from .usb_export import usb_volumes,export_to
from .cloud_queue import DriveQueue
from .mask_training import masked_loss,samples,tensor_sample,collect


def frame(t=0,detections=None,session='s'):
    return {'type':'frame','received_monotonic_s':t,'session':session,'width':160,'height':96,
            'detections':detections or [],'brightness_jump':0,
            'context':{'carState':{'received_age_ms':20,'value':{'steeringAngleDeg':0,'vEgo':10}}}}


def box(cls=2,score=.5,key=1):
    return {'class_id':cls,'confidence':score,'track_id':key,'box':[40,20,100,70]}


class LearningTests(unittest.TestCase):
    def setUp(self):
        root=Path(os.environ['SIDEVISION_TEST_ROOT']);root.mkdir(parents=True,exist_ok=True)
        self.root=Path(tempfile.mkdtemp(prefix='learning-',dir=root))

    def package(self):
        image=np.zeros((96,160,3),np.uint8);ok,jpeg=cv2.imencode('.jpg',image);assert ok
        masks=np.zeros((2,96,160),bool);masks[0,40:]=1;masks[1,:,60:62]=1
        rows=[(frame(i*.1,[box()]),jpeg.tobytes(),masks) for i in range(4)]
        return event_archive(self.root/'event.zip',rows,{'model':'test'},[{'time_s':.1,'code':'vehicle_class_duplicate'}])

    def test_duplicate_requires_persistence(self):
        rules=CandidateRules()
        for i in range(2):
            row=frame(i*.1,[box()]);row['raw_detections']=[box(),box(7)]
            self.assertEqual(rules.update(row),[])
        row=frame(.2,[box()]);row['raw_detections']=[box(),box(7)]
        self.assertIn('vehicle_class_duplicate',rules.update(row))

    def test_flash_not_edge_or_gap(self):
        r=CandidateRules();r.update(frame());r.update(frame(.1,[box()]))
        self.assertEqual(r.update(frame(.2)),[])
        self.assertEqual(r.update(frame(.3)),[])
        self.assertIn('brief_object_flash',r.update(frame(.5)))
        r=CandidateRules();r.update(frame());r.update(frame(.1,[box()]));self.assertEqual(r.update(frame(1)),[])
        r=CandidateRules();r.update(frame());b=box();b['box']=[0,0,30,30]
        r.update(frame(.1,[b]));r.update(frame(.3));self.assertEqual(r.update(frame(.5)),[])

    def test_manual_alone_never_candidate(self):
        r=CandidateRules()
        for i in range(20):
            row=frame(i*.1);row['context']['carState']['value'].update(brakePressed=True,gasPressed=True,steeringPressed=True)
            self.assertEqual(r.update(row),[])

    def test_missing_car_timestamp_disables_road_trigger(self):
        r=CandidateRules();row=frame()
        row['context']['carState']['received_age_ms']=None
        self.assertEqual(r.update(row,np.zeros((2,96,160),bool)),[])

    def test_ntfs_and_fat32_are_selected_without_formatting(self):
        for filesystem in ('ntfs','ntfs3','vfat'):
            tree={'blockdevices':[{'path':'/dev/sda','tran':'usb','type':'disk','children':[
                {'path':'/dev/sda1','type':'part','fstype':filesystem,'uuid':'1234-ABCD','ro':False,'mountpoints':['/media/usb']}]}]}
            self.assertEqual(usb_volumes(tree)[0]['filesystem'],filesystem)
            tree['blockdevices'][0]['children'][0]['ro']=True
            self.assertEqual(usb_volumes(tree),[])

    def test_road_jump_turn_and_brightness_suppression(self):
        mask=np.zeros((2,96,160),bool);changed=mask.copy();changed[0,40:]=1
        r=CandidateRules();r.update(frame(0),mask);r.update(frame(.1),changed)
        self.assertIn('road_or_lane_discontinuity',r.update(frame(.2),changed))
        r=CandidateRules();r.update(frame(),mask)
        for t in (.1,.2):
            row=frame(t);row['brightness_jump']=.3;self.assertEqual(r.update(row,changed),[])

    def test_package_editor_and_usb_roundtrip(self):
        p=self.package();meta,rows,data=read_event(p);self.assertEqual(len(rows),4)
        review=import_event(p,self.root/'inbox');self.assertEqual(import_event(p,self.root/'inbox'),review)
        cap=cv2.VideoCapture(str(review/'preview.mp4'));n=0
        while cap.read()[0]:n+=1
        cap.release();self.assertEqual(n,4)
        usb=self.root/'usb';usb.mkdir();(usb/'user.txt').write_text('keep')
        self.assertEqual(export_to(self.root,usb)['copied'],1)
        self.assertEqual(export_to(self.root,usb)['copied'],0)
        self.assertEqual((usb/'user.txt').read_text(),'keep');self.assertTrue(p.exists())

    def test_traversal_or_tampering_rejected(self):
        p=self.package()
        with zipfile.ZipFile(p,'a') as z:z.writestr('../bad','bad')
        with self.assertRaises(ValueError):read_event(p)

    def test_usb_only_and_root_disk_excluded(self):
        node={'path':'/dev/sda1','type':'part','fstype':'exfat','uuid':'1234-ABCD','ro':False,'mountpoints':['/media/test']}
        tree={'blockdevices':[{'path':'/dev/sda','type':'disk','tran':'usb','children':[node]},
                              {'path':'/dev/nvme0n1','type':'disk','tran':'nvme','children':[dict(node)]}]}
        self.assertEqual(len(usb_volumes(tree)),1)
        tree['blockdevices'][0]['children'].append({**node,'mountpoints':['/']})
        self.assertEqual(usb_volumes(tree),[])

    def test_cloud_dedup_and_hash_verified(self):
        p=self.package();r=DriveQueue({'folder_id':'abcdef123456','rclone_config':'dummy'})
        digest=hashlib.md5(p.read_bytes()).hexdigest()
        def fake(*args):
            return json.dumps({'Size':p.stat().st_size,'Hashes':{'md5':digest}}) if args[0]=='lsjson' else ''
        with patch.object(r,'call',side_effect=fake):
            self.assertEqual(r.drain(self.root),1);self.assertEqual(r.drain(self.root),0)
        self.assertTrue(p.exists())

    def test_mask_loss_ignores_unreviewed_pixels(self):
        import torch
        labels=torch.full((1,2,8,8),255,dtype=torch.uint8);labels[0,0,1:3,1:3]=1
        road=torch.full((1,2,8,8),.4,requires_grad=True);lane=torch.full_like(road,.4,requires_grad=True)
        loss=masked_loss((road,lane),labels);loss.backward()
        self.assertEqual(float(road.grad[:,:,4:,4:].abs().sum()),0)
        self.assertIsNone(lane.grad)

    def test_collect_and_route_leak_guard(self):
        p=self.package();review=import_event(p,self.root/'inbox');folder=review/'mask-labels';folder.mkdir()
        from .core import sha256
        for i,split in enumerate(('train','val')):
            image=review/'images'/f'{i:06d}.jpg';labels=folder/f'{i:06d}.npz'
            np.savez_compressed(labels,labels=np.zeros((2,96,160),np.uint8))
            labels.with_suffix('.json').write_text(json.dumps({'origin':'human_pixels','split':split,'route_id':'same',
                     'image':str(image),'image_sha256':sha256(image),'labels_sha256':sha256(labels),'changed_utc_s':i}))
        with self.assertRaises(ValueError):
            collect(review,self.root/'library');samples(self.root/'library')


if __name__=='__main__':unittest.main()
