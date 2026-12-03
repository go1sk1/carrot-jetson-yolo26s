import json
import os
from pathlib import Path
import tempfile
import unittest
from .cooperative import load_config,identity,digest,SOURCES,MODELS
from .boot import bootstrap_text


class CooperativeConfigurationTests(unittest.TestCase):
    def test_unknown_runtime_and_changed_engine_cannot_enable_scheduler(self):
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT'],prefix='cooperative-pins-') as tmp:
            root=Path(tmp)/'addon';runtime=Path(tmp)/'runtime'
            for name in SOURCES:
                p=runtime/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(name.encode())
            (root/'models').mkdir(parents=True)
            for name in MODELS:(root/'models'/name).write_bytes(name.encode())
            self.assertIsNone(load_config(root,runtime))
            config={'schema':1,'enabled':True,'control_enabled':False,
                    'sources':{n:digest(runtime/n) for n in SOURCES},
                    'models':{n:digest(root/'models'/n) for n in MODELS}}
            config['identity']=identity(config)
            (root/'cooperative-config.json').write_text(json.dumps(config))
            self.assertEqual(load_config(root,runtime,True)['identity'],config['identity'])
            (root/'models'/MODELS[0]).write_bytes(b'updated model')
            with self.assertRaisesRegex(ValueError,'timing must be validated'):load_config(root,runtime,True)
            (runtime/SOURCES[0]).write_bytes(b'upstream update')
            with self.assertRaisesRegex(ValueError,'runtime changed'):load_config(root,runtime)
            config['enabled']=False
            (root/'cooperative-config.json').write_text(json.dumps(config))
            self.assertIsNone(load_config(root,runtime,True))

    def test_gpu_initialization_cannot_run_before_offroad_preparation(self):
        import importlib.util,sys
        from types import SimpleNamespace
        from unittest.mock import patch
        stubs={} if importlib.util.find_spec('aiohttp') else {'aiohttp':SimpleNamespace()}
        with patch.dict(sys.modules,stubs):
            from .live import Detector
        from .gpu_schedule import GpuDeferred
        detector=Detector(SimpleNamespace(cooperative_schedule=Path('/run/example')))
        with self.assertRaises(GpuDeferred):detector.process(object(),'test',0)
        self.assertIsNone(detector.engine)
        self.assertIsNone(detector.road_engine)

    def test_boot_order_installs_hook_before_primary_without_network_wait(self):
        text=bootstrap_text(cooperative=True)
        self.assertIn('Before=carrot-jetlink.service',text)
        self.assertNotIn('network-online.target',text)
        self.assertNotIn('Before=carrot-jetlink.service',bootstrap_text())


if __name__=='__main__':unittest.main()
