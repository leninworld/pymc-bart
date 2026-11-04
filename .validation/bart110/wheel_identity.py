"""Check the clean installed wheel's exact candidate code and distribution metadata."""
from email.parser import BytesParser
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import zipfile

import pymc_bart

manifest=json.loads(Path('/packet/manifest.json').read_text())
wheel=Path(sys.argv[1])
with zipfile.ZipFile(wheel) as archive:
    names=[n for n in archive.namelist() if n.endswith('.dist-info/METADATA')]
    if len(names)!=1:raise RuntimeError('WHEEL_METADATA')
    expected=BytesParser().parsebytes(archive.read(names[0]))['Version']
module=Path(pymc_bart.__file__).resolve()
if not module.is_relative_to(Path(sys.prefix).resolve()):
    raise RuntimeError('INSTALLED_PREFIX')
actual=hashlib.sha256(module.with_name('utils.py').read_bytes()).hexdigest()
if actual!=manifest['overlay_sha256']['pymc_bart/utils.py']:
    raise RuntimeError('INSTALLED_UTILS_HASH')
if importlib.metadata.version('pymc-bart')!=expected:
    raise RuntimeError('INSTALLED_VERSION')
if not callable(pymc_bart.plot_ice):raise RuntimeError('INSTALLED_API')
print(json.dumps({'module':str(module),'utils_sha256':actual,'version':expected}))
