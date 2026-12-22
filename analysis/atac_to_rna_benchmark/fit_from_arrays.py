"""Minimal reuse of the exported, training-fitted dense NumPy arrays."""
from pathlib import Path
import argparse
import numpy as np
from sklearn.linear_model import Ridge
import json

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arrays',type=Path,default=root/'output/arrays')
    p.add_argument('--output',type=Path,default=root/'output/predicted_from_arrays.npy')
    a=p.parse_args()
    x_train=np.load(a.arrays/'X_train.npy',mmap_mode='r',allow_pickle=False)
    y_train=np.load(a.arrays/'Y_train.npy',mmap_mode='r',allow_pickle=False)
    x_test=np.load(a.arrays/'X_test.npy',mmap_mode='r',allow_pickle=False)
    model=Ridge(alpha=json.loads((a.arrays.parent/'config.json').read_text())['ridge_alpha']).fit(x_train,y_train)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.save(a.output,model.predict(x_test),allow_pickle=False)
    print(f'Trained from NumPy arrays and saved predictions to {a.output}')
