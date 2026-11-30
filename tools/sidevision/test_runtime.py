"""Regression test: Explorer launch without Codex's inherited DLL paths."""
import os
import subprocess
import sys
import unittest
from pathlib import Path


class RuntimeTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'win32', 'Windows DLL regression')
    def test_torch_without_codex_path(self):
        windows = Path(os.environ['SystemRoot'])
        env = dict(os.environ, PATH=os.pathsep.join(map(str, [windows / 'System32', windows])),
                   PYTHONDONTWRITEBYTECODE='1')
        result = subprocess.run([sys.executable, '-B', '-c',
            'from tools.sidevision.runtime import configure_runtime; '
            'configure_runtime(); configure_runtime(); '
            'import torch; assert (torch.ones(2) + 1).tolist() == [2, 2]'],
            cwd=Path(__file__).resolve().parents[2], env=env,
            capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
