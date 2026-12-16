"""Build the anonymous supporting files from the project root. No working tree history."""
from pathlib import Path
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED
import sys

def package(out):
    inputs=[Path(n) for n in ('Makefile','LICENSE','requirements.txt','docs/design.md','docs/review-plan.md','docs/masked-reading.md','docs/masked-reading.csv','docs/label-map.json','docs/replication-plan.md','work/matched/pairs.csv')]
    for pattern in ('src/*.py','tests/*.py','archive/*.csv','results/*.csv','results/*.csv.gz','work/matched/*.parquet'):
        inputs.extend(sorted(Path('.').glob(pattern)))
    assert len([f for f in inputs if f.suffix=='.parquet'])==330
    with ZipFile(out,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        checks=[]
        # The separate supplement contains code and results only.
        instructions = Path('docs/reproduction.md').read_text().replace('../LICENSE', 'LICENSE').encode()
        instructions = b'\n'.join(line for line in instructions.split(b'\n')
                                  if not line.startswith(b'Run **make paper**'))
        z.writestr('README.md', instructions)
        checks.append(hashlib.sha256(instructions).hexdigest()+'  README.md')
        for f in inputs:
            content=f.read_bytes()
            z.writestr(f.as_posix(),content)
            checks.append(hashlib.sha256(content).hexdigest()+'  '+f.as_posix())
        z.writestr('SHA256SUMS','\n'.join(checks)+'\n')
if __name__=='__main__':
    package(sys.argv[1])
