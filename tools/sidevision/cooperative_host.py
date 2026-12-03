"""Run the unchanged Carrot server with opt-in primary-priority GPU scheduling."""
import os
from pathlib import Path
import runpy
import sys


def main():
    server=Path('/opt/carrot-jetlink/current/tools/jetlink/server.py')
    root=server.resolve().parents[2]
    addon=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(addon))
    try:
        from tools.sidevision.cooperative import load_config
        from tools.sidevision.gpu_schedule import PrimarySchedule
        config=load_config(addon,verify_models=True)
        if not config:raise ValueError('Cooperative observation is disabled')
        sys.path[:0]=[str(root/'tools/jetlink'),str(root/'third_party/jetlink'),str(root)]
        from jetlink.server.session import Session
        schedule=PrimarySchedule('/run/carrot-jetlink',identity=config['identity'])
        original=Session._infer
        def timed_infer(self,loaded,msg):
            return schedule.run(lambda:original(self,loaded,msg))
        Session._infer=timed_infer
    except Exception as error:
        print('Sidevision scheduling unavailable; starting original server: '+str(error),flush=True)
        os.execv(sys.executable,[sys.executable,str(server),*sys.argv[1:]])
    sys.argv=[str(server),*sys.argv[1:]]
    runpy.run_path(str(server),run_name='__main__')


if __name__=='__main__':main()
