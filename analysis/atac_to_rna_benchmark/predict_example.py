"""Predict the example's test cells using ATAC and the saved model only."""
from pathlib import Path
import argparse
import numpy as np
from load_example import load_counts,predict_atac

if __name__=='__main__':
    root=Path(__file__).resolve().parent;p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=root/'data');p.add_argument('--model',type=Path,default=root/'output/model.npz')
    p.add_argument('--output',type=Path,default=root/'output/predicted_rna_replayed.npy')
    a=p.parse_args();rows=np.load(a.data/'test_rows.npy',allow_pickle=False)
    with np.load(a.model,allow_pickle=False) as model:pred=predict_atac(load_counts(a.data,'atac')[rows],model)
    a.output.parent.mkdir(parents=True,exist_ok=True);np.save(a.output,pred,allow_pickle=False)
    print(f'Saved {pred.shape[0]} cells × {pred.shape[1]} predicted RNA targets to {a.output}')
