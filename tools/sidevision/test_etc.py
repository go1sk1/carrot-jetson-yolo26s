import unittest
from .dataset import CLASSES,validate_annotations,yolo_labels
from .runner import canonical_class_map
from .training import training_class_map,remap_labels


class EtcTest(unittest.TestCase):
    def test_runtime_revision_tracks_loaded_release(self):
        from .viewer_diagnostics import runtime_revision
        for version in ('2026.12.04.13','2026.12.04.15'):
            self.assertEqual(runtime_revision('/root/app-updater/releases/'+version+'/tools/sidevision/viewer_diagnostics.py'),version)

    def test_development_source_never_claims_installed_release(self):
        from .viewer_diagnostics import runtime_revision
        self.assertEqual(runtime_revision('/workspace/carrot-jetson/tools/sidevision/viewer_diagnostics.py'),'development')

    def test_etc_roundtrip_preserves_existing_ids(self):
        frame={'index':0,'width':100,'height':100,'reviewed':True,
               'boxes':[{'class_id':80,'box':[10,20,30,40]},{'class_id':7,'box':[40,50,60,70]}]}
        validate_annotations({'schema':'sidevision-annotations-v1','frames':[frame]})
        text=yolo_labels(frame)
        self.assertEqual([r.split()[0] for r in text.splitlines()],['6','5'])
        names=list(CLASSES.values());_,mapping=training_class_map(names)
        self.assertEqual(remap_labels(text,mapping),text)
        self.assertEqual(canonical_class_map(names),{0:0,1:1,2:2,3:3,4:5,5:7,6:80})

    def test_legacy_model_cannot_silently_drop_etc(self):
        _,mapping=training_class_map(list(CLASSES.values())[:6])
        with self.assertRaises(ValueError):remap_labels('6 .5 .5 .2 .2',mapping)
        self.assertEqual(canonical_class_map(list(CLASSES.values())[:6]),{0:0,1:1,2:2,3:3,4:5,5:7})

    def test_etc_is_not_coco_toothbrush(self):
        self.assertEqual(canonical_class_map({0:'person',79:'toothbrush',80:'etc'}),{0:0,79:79,80:80})
