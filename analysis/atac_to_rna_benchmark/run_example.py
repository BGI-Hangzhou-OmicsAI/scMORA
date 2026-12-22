"""Run the single-library usage example, render Figure 5 and verify the outputs."""
from pathlib import Path
import argparse
import os
import subprocess
import sys


def run(root):
    root=Path(root).resolve()
    code=Path(__file__).resolve().parent
    env=os.environ.copy()
    env.setdefault('OPENBLAS_NUM_THREADS','2')
    env.setdefault('OMP_NUM_THREADS','2')
    steps=[
        ['train_example.py','--data',str(root/'data'),'--output',str(root/'output')],
        ['predict_example.py','--data',str(root/'data'),'--model',str(root/'output/model.npz'),'--output',str(root/'output/predicted_rna_replayed.npy')],
        ['plot_figure5.py','--root',str(root)],
        ['validate_example.py','--root',str(root)],
    ]
    for script,*args in steps:
        print(f'Running {script}',flush=True)
        subprocess.run([sys.executable,str(code/script),*args],check=True,env=env)
    print(f'Completed. Figure: {root / "figures/Figure_5_AI_usage_example.png"}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    run(p.parse_args().root)
