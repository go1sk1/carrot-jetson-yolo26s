"""Stable SSH entry point for the verified active program's correction store."""
import fcntl
from pathlib import Path
import runpy
import sys

ROOT=Path('/run/carrot-data/sidevision-learning')


def main():
    manager=runpy.run_path(str(ROOT/'app-updater/app_updater.py'))
    with manager['plain'](ROOT/'app-updater/update.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        selected=manager['state'](ROOT)
        if selected.get('transaction'):raise RuntimeError('Wait for application update recovery')
        source,_=manager['verified_folder'](ROOT,selected['active'])
        sys.path.insert(0,str(source))
        runpy.run_module('tools.sidevision.correction_store',run_name='__main__')


if __name__=='__main__':main()
