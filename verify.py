from pathlib import Path
import hashlib,json,ast
p=Path(__file__).resolve().parent
for line in (p/'SHA256SUMS.txt').read_text().splitlines():
    digest,name=line.split('  ',1)
    assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,name
for f in (p/'research').glob('*.json'): json.loads(f.read_text())
for f in (p/'research').glob('*.py'): ast.parse(f.read_text())
print('Integrity, JSON parsing and Python syntax checks passed.')
