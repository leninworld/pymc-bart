"""Record the actual import source and PyTensor linker, without fallback claims."""
import json
from pathlib import Path
import sys

import pymc_bart
import pytensor

wanted=sys.argv[1]
module=Path(pymc_bart.__file__).resolve()
if not module.is_relative_to(Path(sys.argv[2]).resolve()):raise RuntimeError('SOURCE_IMPORT')
if pytensor.config.linker!=wanted:raise RuntimeError('LINKER_MISMATCH')
if wanted=='cvm' and not pytensor.config.cxx:raise RuntimeError('CXX_FALLBACK')
print(json.dumps({'source':str(module),'linker':pytensor.config.linker,'cxx':pytensor.config.cxx}))
