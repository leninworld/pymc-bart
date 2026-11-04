"""Executed only in one approved hosted Docker container; never imported on the Mac."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

P = Path('/packet')
W = Path('/work')
O = Path('/out')
M = json.loads((P / 'manifest.json').read_text())
MODE, VERSION, LINKER = sys.argv[1:]
END = time.monotonic() + 1100
steps = []
result = {'mode': MODE, 'python': VERSION, 'linker': LINKER, 'steps': steps, 'pass': False}
os.environ.update(MPLBACKEND='Agg', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', PYTENSOR_FLAGS='linker=' + LINKER,
                  PIP_NO_INDEX='1', PIP_FIND_LINKS='/wheels', PIP_DISABLE_PIP_VERSION_CHECK='1',
                  HOME='/work/home', PRE_COMMIT_HOME='/work/precommit',
                  VIRTUALENV_NO_PERIODIC_UPDATE='1', VIRTUALENV_DOWNLOAD='0')
(W / 'home').mkdir(exist_ok=True)
source = W / 'source'
venv = Path('/environment')
python = str(venv / 'bin/python')

def run(name, argv, cwd=source, expected=(0,), timeout=600):
    budget = min(timeout, END - time.monotonic())
    if budget <= 0:
        raise RuntimeError('CASE_DEADLINE')
    with (O / (name + '.stdout')).open('wb') as out, (O / (name + '.stderr')).open('wb') as err:
        r = subprocess.run(argv, cwd=cwd, stdout=out, stderr=err, timeout=budget)
    steps.append({'name': name, 'exit': r.returncode})
    if r.returncode not in expected:
        raise RuntimeError(name + ' failed')

def install(group):
    run('install-' + group, [python, '-m', 'pip', 'install', '--no-index', '--find-links=/wheels',
                           '--require-hashes', '--only-binary=:all:', '-r', str(P/'locks'/(group+'.txt'))])

try:
    if os.uname().machine != 'aarch64' or sys.version.split()[0] != M['lanes']['tests'+VERSION.replace('.','')]['python']:
        raise RuntimeError('PLATFORM_OR_PYTHON_IDENTITY')
    needed=['gcc','g++'] if MODE in ['baseline','test'] else ['git'] if MODE=='finish' else ['make']
    for tool in needed:
        if shutil.which(tool) is None:raise RuntimeError('TOOLCHAIN_MISSING:'+tool)
    # The resolver's exact selected wheel tags must match this real interpreter before installation.
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    tags = set(sys_tags())
    groups = ['tests'+VERSION.replace('.','')]
    if MODE == 'finish':
        groups += ['hooks313', 'build313']
    if MODE == 'docs':
        groups = ['docs312', 'build313']
    for group in groups:
        for artifact in M['lanes'][group]['artifacts']:
            if not (parse_wheel_filename(artifact['filename'])[3] & tags):
                raise RuntimeError('WHEEL_TAG_MISMATCH:'+artifact['filename'])
    if not (venv/'bin/python').exists():
        run('venv', [sys.executable, '-m', 'venv', str(venv)])
    for group in groups:
        install(group)
    run('pip-check', [python, '-m', 'pip', 'check'])
    # Source is imported directly; building/installing the distribution has its own complete finish check.
    os.environ['PYTHONPATH'] = str(source)
    run('source-linker-probe', [python, str(P/'probe.py'), LINKER, str(source)])
    if MODE == 'baseline':
        run('baseline-full', [python, '-m', 'pytest', '-vv', '--cov=pymc_bart', '--cov-report=term',
                             '--cov-report=xml:'+str(O/'baseline-coverage.xml'),
                             '--junitxml='+str(O/'baseline.xml'), 'tests'])
        run('render-before', [python, str(P/'plots.py'), str(O/'plots')])
        import hashlib
        data=(P/'overlay/tests/test_utils.py').read_bytes()
        if hashlib.sha256(data).hexdigest()!=M['overlay_sha256']['tests/test_utils.py']:
            raise RuntimeError('BASELINE_TEST_HASH')
        (source/'tests/test_utils.py').write_bytes(data)
        run('fail-before', [python, '-m', 'pytest', '-vv', 'tests/test_utils.py',
                           '-k', 'TestDiscreteICE or test_ice_multioutput_mapping or test_ice_discrete_recovers_effect',
                           '--junitxml='+str(O/'fail-before.xml')], expected=(1,))
        cases = list(ET.parse(O/'fail-before.xml').iter('testcase'))
        failing = ('test_sorted_connectors', 'test_mixed_variable_mapping',
                   'test_unique_covariate_discrete', 'test_supplied_axes',
                   'test_ice_multioutput_mapping', 'test_ice_discrete_recovers_effect')
        if len(cases) != 27:
            raise RuntimeError('UNEXPECTED_BASELINE_COLLECTION')
        for case in cases:
            failed = case.find('failure') is not None
            should_fail = case.attrib['name'].startswith(failing)
            if case.find('error') is not None or case.find('skipped') is not None or failed != should_fail:
                raise RuntimeError('UNEXPECTED_BASELINE_STATUS:'+case.attrib['name'])
    elif MODE == 'test':
        run('candidate-full', [python, '-m', 'pytest', '-vv', '--cov=pymc_bart', '--cov-report=term',
                               '--cov-report=xml:'+str(O/'coverage.xml'),
                               '--junitxml='+str(O/'tests.xml'), 'tests'])
        if VERSION == '3.12' and LINKER == 'cvm':
            run('render-after', [python, str(P/'plots.py'), str(O/'plots')])
    elif MODE == 'finish':
        run('git-init', ['git', 'init', '--quiet'])
        run('git-add', ['git', 'add', '.'])
        config = (source/'.pre-commit-config.yaml').read_text()
        for old,key,repo in [('v0.17.1','ruff','astral-sh/ruff-pre-commit'),
                             ('v2.4.0','mypy','pre-commit/mirrors-mypy'),
                             ('v6.0.0','hooks','pre-commit/pre-commit-hooks')]:
            for before,after in [('rev: '+old,'rev: '+M['hook_commits'][key]),
                                 ('repo: https://github.com/'+repo,'repo: file:///hook-repos/'+key)]:
                if config.count(before)!=1:raise RuntimeError('HOOK_CONFIG_PIN:'+before)
                config=config.replace(before,after)
        (W/'hooks.yaml').write_text(config)
        os.environ['GIT_ALLOW_PROTOCOL'] = 'file'
        os.environ['PIP_CONSTRAINT'] = str(P/'constraints313.txt')
        run('precommit-all', [python, '-m', 'pre_commit', 'run', '--all-files', '--config', str(W/'hooks.yaml')])
        os.environ.pop('PIP_CONSTRAINT', None)
        # Hooks that rewrite a file are failures above, not silently accepted changes.
        run('mypy', [python, '-m', 'mypy', '--ignore-missing-imports', 'pymc_bart'])
        run('build', [python, '-m', 'build', '--no-isolation', '--outdir', str(O/'dist')])
        clean = W/'installed'
        run('clean-venv', [sys.executable, '-m', 'venv', str(clean)])
        run('installed-deps', [str(clean/'bin/python'), '-m', 'pip', 'install', '--no-index',
                              '--find-links=/wheels', '--require-hashes', '-r', str(P/'locks/tests313.txt')])
        wheels = list((O/'dist').glob('*.whl'))
        if len(wheels) != 1 or len(list((O/'dist').glob('*.tar.gz'))) != 1:
            raise RuntimeError('DISTRIBUTIONS_MISSING')
        os.environ.pop('PYTHONPATH', None)
        run('install-wheel', [str(clean/'bin/python'), '-m', 'pip', 'install', '--force-reinstall', '--no-deps', str(wheels[0])], cwd=W)
        run('installed-import', [str(clean/'bin/python'), str(P/'wheel_identity.py'), str(wheels[0])], cwd=W)
    elif MODE == 'docs':
        os.environ['PATH'] = str(venv/'bin') + ':/packet/bin:' + os.environ['PATH']
        if shutil.which('wget')!='/packet/bin/wget' or not os.access('/packet/bin/wget',os.X_OK):
            raise RuntimeError('DOC_INPUT_SHIM')
        # The reviewed wget shim supplies immutable copies of the five upstream inputs.
        run('docs', ['make', 'html'], cwd=source/'docs')
        import hashlib
        urls=(O/'wget.log').read_text().splitlines()
        if len(urls)!=5 or len(set(urls))!=5:raise RuntimeError('DOC_DOWNLOAD_COUNT')
        for item in M['docs_inputs']:
            data=(source/'docs/examples'/item['name']).read_bytes()
            oid=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if oid!=item['oid'] or len(data)!=item['bytes']:raise RuntimeError('DOC_CONSUMED_INPUT')
        html = source/'docs/_build/html'
        for item in M['docs_inputs']:
            if item['name'].endswith('.ipynb') and not (html/'examples'/item['name'].replace('.ipynb','.html')).is_file():
                raise RuntimeError('NOTEBOOK_HTML_MISSING:'+item['name'])
        shutil.copytree(html, O/'html')
    else:
        raise RuntimeError('UNKNOWN_MODE')
    result['pass'] = True
except BaseException:
    result['error'] = traceback.format_exc()
    raise
finally:
    peak = Path('/sys/fs/cgroup/memory.peak')
    result['memory_peak_bytes'] = int(peak.read_text()) if peak.exists() else None
    (O/'result.json').write_text(json.dumps(result, indent=2))
