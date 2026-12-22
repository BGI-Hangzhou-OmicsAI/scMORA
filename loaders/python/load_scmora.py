"""Short import facade for the public scMORA loaders.

Five-line manifest example. Set ``SCMORA_HF_MANIFEST`` and ``SCMORA_HF_ROOT`` to
release-provided paths. Set ``SCMORA_METADATA`` to the companion metadata NPZ to
enable the optional doublet filter::

    import os
    from loaders.python.load_scmora import load_library_from_manifest
    b = load_library_from_manifest("SCMORA-L000001", manifest_file=os.environ["SCMORA_HF_MANIFEST"], local_dir=os.environ["SCMORA_HF_ROOT"], metadata_file=os.environ.get("SCMORA_METADATA"), keep_if_excluding_doublets=True)
    print(b["rna"].shape, b["atac"].shape, len(b["cells"]))
"""
try:
    from .load_hf_npz import load_library, load_library_from_manifest, load_sparse_npz
except ImportError:
    from load_hf_npz import load_library, load_library_from_manifest, load_sparse_npz

__all__ = ["load_library", "load_library_from_manifest", "load_sparse_npz"]

if __name__ == "__main__":
    from load_hf_npz import main
    main()
