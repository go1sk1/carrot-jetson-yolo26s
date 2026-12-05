import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import unittest
ROOT=next(p for p in Path(__file__).absolute().parents
          if (p/'app-source/tools/sidevision/trial_capture.py').is_file() or (p/'tools/sidevision/trial_capture.py').is_file())
SOURCE=ROOT/'app-source' if (ROOT/'app-source').is_dir() else ROOT
TESTS=ROOT/'tests' if (ROOT/'tests/test_trial_capture.py').is_file() else Path(__file__).absolute().parent
os.environ['SIDEVISION_TEST_ROOT']=str(ROOT/'temporary/tests')
sys.path[:0]=[str(SOURCE),str(ROOT/'temporary/deps')]
import tools.sidevision
tools.sidevision.__path__.append(str(TESTS))
loader=unittest.TestLoader();suite=unittest.TestSuite()
for name in ('test_trial_capture','test_research_sampling','test_research_recording','test_rlog_capture'):
    suite.addTests(loader.loadTestsFromName('tools.sidevision.'+name))
stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
(ROOT/'verification').mkdir(exist_ok=True)
(ROOT/'verification/python-tests.txt').write_text(stream.getvalue(),encoding='utf-8')
value={'passed':result.wasSuccessful(),'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped)}
(ROOT/'verification/python-tests.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
print(json.dumps(value))
if not result.wasSuccessful():print(stream.getvalue());raise SystemExit(1)
