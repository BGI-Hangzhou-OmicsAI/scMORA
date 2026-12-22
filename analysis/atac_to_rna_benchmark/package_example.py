"""Create a portable example ZIP; manuscript backups stay outside the archive."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile


def files(root):
    selected=[]
    for folder in ['data','output','figures','tables','sources','validation']:
        selected.extend(p for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    selected.extend(p for p in root.glob('*.py') if p.is_file() and p.name != Path(__file__).name)
    for name in ['README.md','requirements.txt']:
        if (root/name).is_file():
            selected.append(root/name)
    return sorted(selected,key=lambda p:p.relative_to(root).as_posix())


def run(root,output):
    root=root.resolve();output=output.resolve();output.parent.mkdir(parents=True,exist_ok=True)
    selected=files(root)
    if output.is_relative_to(root):
        raise ValueError('Write the archive outside the example directory')
    hashes={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in selected}
    index=json.dumps(hashes,indent=2,ensure_ascii=False)+'\n'
    entries=[(p.relative_to(root).as_posix(),p.read_bytes()) for p in selected]+[('package_sha256.json',index.encode('utf-8'))]
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,payload in entries:
            item=zipfile.ZipInfo('scmora_atac_to_rna_benchmark_1.0.0/'+name,date_time=(2026,12,22,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED;item.external_attr=0o644<<16
            z.writestr(item,payload,compresslevel=6)
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        for name,expected in hashes.items():
            assert hashlib.sha256(z.read('scmora_atac_to_rna_benchmark_1.0.0/'+name)).hexdigest()==expected
    print(json.dumps({'archive':str(output),'files':len(entries),'bytes':output.stat().st_size,'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'verified':True},indent=2))


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=root)
    p.add_argument('--output',type=Path,default=root.parent/'scmora_atac_to_rna_benchmark_1.0.0.zip')
    a=p.parse_args();run(a.root,a.output)

