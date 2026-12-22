"""Read the paired NumPy/CSR example without requiring H5MU or a running server."""
from pathlib import Path
import numpy as np
from scipy import sparse


def load_counts(data_dir, modality):
    """Rows are the shared cell_ids.npy axis; columns follow the feature table."""
    if modality not in ('rna', 'atac'):
        raise ValueError('modality must be rna or atac')
    p = Path(data_dir) / modality
    shape = tuple(np.load(p / 'shape.npy', allow_pickle=False))
    return sparse.csr_matrix((
        np.load(p / 'data.npy', mmap_mode='r', allow_pickle=False),
        np.load(p / 'indices.npy', mmap_mode='r', allow_pickle=False),
        np.load(p / 'indptr.npy', mmap_mode='r', allow_pickle=False)), shape=shape)


def split_rows(data_dir):
    p = Path(data_dir)
    rows = {s: np.load(p / f'{s}_rows.npy', allow_pickle=False) for s in ('train', 'validation', 'test')}
    n = len(np.load(p / 'cell_ids.npy', allow_pickle=False))
    joined = np.concatenate(list(rows.values()))
    if len(joined) != n or not np.array_equal(np.sort(joined), np.arange(n)):
        raise ValueError('Splits must partition the shared cell axis exactly')
    return rows


def transform_atac(counts, model):
    """Use only ATAC plus fitted parameters; no RNA or cell-type input."""
    z = counts[:, model['peak_columns']].astype(np.float32).copy().tocsr()
    z.data[:] = 1
    tf = sparse.diags(1 / np.maximum(np.asarray(z.sum(axis=1)).ravel(), 1)) @ z
    tf = tf.multiply(model['idf']).tocsr()
    tf.data = np.log1p(tf.data * 1e4)
    return tf @ model['svd_components'].T


def predict_atac(counts, model):
    return transform_atac(counts, model) @ model['coef'].T + model['intercept']
