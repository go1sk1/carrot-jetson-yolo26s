import unittest
from unittest.mock import patch
from .training import check_separation, validate_settings, training_class_map, remap_labels
from .runner import canonical_class_map


class TrainingTest(unittest.TestCase):
    def test_pretrained_classes_keep_bus_and_truck_ids(self):
        names=['person','bicycle','car','motorcycle','airplane','bus','train','truck']
        kept,mapping=training_class_map(names)
        self.assertEqual(len(kept),8)
        self.assertEqual(remap_labels('4 .5 .5 .2 .2\n5 .4 .4 .1 .1\n',mapping),
                         '5 .5 .5 .2 .2\n7 .4 .4 .1 .1\n')
        with self.assertRaises(ValueError):training_class_map(['car','truck'])

    def test_six_class_continuation_keeps_head_and_empty_negative(self):
        names=['person','bicycle','car','motorcycle','bus','truck']
        _,mapping=training_class_map(names)
        self.assertEqual(mapping,dict(enumerate(range(6))))
        self.assertEqual(remap_labels('',mapping),'')
    def test_same_drive_different_segments_rejected(self):
        with self.assertRaises(ValueError):
            check_separation({'route_ids':{'same-drive'}},{'route_ids':{'same-drive'}})
    def test_settings_require_validation_confirmation(self):
        config={'epochs':1,'batch':2,'imgsz':64,'device':'cpu','separate_drive_confirmed':True}
        validate_settings(config)
        for key,value in [('epochs',0),('batch',-1),('imgsz',65),('device','auto'),('separate_drive_confirmed',False)]:
            with self.subTest(key=key), self.assertRaises(ValueError):validate_settings({**config,key:value})

    def test_same_source_is_rejected(self):
        with self.assertRaises(ValueError):
            check_separation({'source_hashes':{'same'}},{'source_hashes':{'same'}})

    def test_same_image_is_rejected_even_after_rename(self):
        train={'source_hashes':{'a'},'pairs':[('image-a','label')]}
        val={'source_hashes':{'b'},'pairs':[('image-b','label')]}
        with patch('tools.sidevision.training.sha256',return_value='same-image'), self.assertRaises(ValueError):
            check_separation(train,val)

    def test_native_six_classes_map_to_editor_coco_ids(self):
        names=['person','bicycle','car','motorcycle','bus','truck']
        self.assertEqual(canonical_class_map(names),{0:0,1:1,2:2,3:3,4:5,5:7})
        self.assertEqual(canonical_class_map({0:'person',7:'truck'}),{0:0,7:7})
