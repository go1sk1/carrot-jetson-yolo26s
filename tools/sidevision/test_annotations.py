import copy
import unittest
from .annotations import model_annotation, restore_policy, included_frames


class InclusionTest(unittest.TestCase):
    def setUp(self):
        self.frames = [{'index':i,'width':100,'height':50,'source_time_s':i/20,
            'detections':[{'class_id':2,'box':[10,10,30,30]}]} for i in range(3)]

    def test_default_includes_model_labels_with_provenance(self):
        result=included_frames(self.frames,{},True)
        self.assertEqual(len(result),3)
        self.assertTrue(all(f['annotation_origin']=='model_unreviewed' for f in result))
        self.assertEqual(included_frames(self.frames,{},False),[])

    def test_correction_included_and_explicit_exclusion_preserved(self):
        edited=model_annotation(self.frames[0]);edited.update(annotation_origin='user_edited',boxes=[])
        excluded=model_annotation(self.frames[1]);excluded.update(reviewed=False,inclusion_explicit=True)
        result=included_frames(self.frames,{0:edited,1:excluded},True)
        self.assertEqual([f['index'] for f in result],[0,2])
        self.assertEqual(result[0]['boxes'],[])
        self.assertEqual(len(included_frames(self.frames,{0:edited,1:excluded},False)),1)

    def test_opening_without_correction_follows_global_option(self):
        annotation=model_annotation(self.frames[0])
        self.assertEqual(included_frames(self.frames,{0:annotation},False),[])
        annotation['inclusion_explicit']=True
        self.assertEqual(len(included_frames(self.frames,{0:annotation},False)),1)

    def test_legacy_corrected_unreviewed_scene_migrates(self):
        frame=model_annotation(self.frames[0]);frame.update(boxes=[],reviewed=False)
        doc={'frames':[frame]};original=copy.deepcopy(doc)
        restored,include=restore_policy(doc,self.frames)
        self.assertTrue(include and restored[0]['reviewed'])
        self.assertEqual(restored[0]['annotation_origin'],'user_edited')
        self.assertEqual(doc,original)

    def test_policy_v2_preserves_exclusions_and_option(self):
        frame=model_annotation(self.frames[0]);frame.update(reviewed=False,inclusion_explicit=True)
        restored,include=restore_policy({'frames':[frame],'inclusion_policy_version':2,'include_untouched':False},self.frames)
        self.assertFalse(include or restored[0]['reviewed'])
