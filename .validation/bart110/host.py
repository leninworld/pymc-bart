"""One hosted validation attempt. No Mac Docker access and no reruns."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import traceback
import time
import urllib.request
import zipfile

P = Path(__file__).resolve().parent
M = json.loads((P/'manifest.json').read_text())
ROOT = P.parents[1]
W = Path(os.environ['RUNNER_TEMP'])/'bart110-validation'
if W.exists():
    raise SystemExit('WORKSPACE_COLLISION')
W.mkdir()
OUT = W/'evidence'
OUT.mkdir()
END = time.monotonic()+max(0,M['prior_attempt']['original_end_epoch']-time.time())
owned = []
result = {'pass':False, 'cases':[], 'start':time.time(), 'scope':'hosted Linux ARM64 Docker'}
transferred = M['prior_attempt']['actual_payload_bytes']

def run(argv, timeout=120):
    left = min(timeout, END-time.monotonic())
    if left <= 0:
        raise RuntimeError('GLOBAL_DEADLINE')
    subprocess.run(argv, check=True, timeout=left)

def fetch(url, dest, cap, sha=None, git_oid=None):
    global transferred
    if dest.exists():
        raise RuntimeError('DOWNLOAD_COLLISION')
    start = time.monotonic()
    with urllib.request.urlopen(url, timeout=20) as response, dest.open('xb') as f:
        if response.geturl().split('/')[2] != url.split('/')[2]:
            raise RuntimeError('REDIRECT_HOST')
        count = 0
        while True:
            if time.monotonic() >= END or time.monotonic()-start > 60:
                raise RuntimeError('TRANSFER_TIMEOUT')
            b = response.read(1024*1024)
            if not b:
                break
            count += len(b); transferred += len(b)
            if count > cap or transferred > M['artifact_payload_cap']:
                raise RuntimeError('TRANSFER_CAP')
            f.write(b)
    data = dest.read_bytes()
    if sha and hashlib.sha256(data).hexdigest() != sha:
        raise RuntimeError('SHA256_MISMATCH')
    if git_oid and hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest() != git_oid:
        raise RuntimeError('GIT_BLOB_MISMATCH')
    return count

def case(name, mode, version, linker, patched, network=False):
    if time.monotonic() >= END:
        raise RuntimeError('GLOBAL_DEADLINE')
    if shutil.disk_usage(W).free < 4*1024**3 or os.statvfs(W).f_favail < 50000:
        raise RuntimeError('CASE_DISK_ADMISSION')
    work = W/'cases'/name; work.mkdir()
    shutil.copytree(W/'pristine-source', work/'source')
    if patched:
        for path, expected in M['overlay_sha256'].items():
            data=(P/'overlay'/path).read_bytes()
            if hashlib.sha256(data).hexdigest()!=expected:
                raise RuntimeError('OVERLAY_HASH')
            (work/'source'/path).write_bytes(data)
    environment=W/('env-docs312' if mode=='docs' else 'env-'+version)
    environment.mkdir(exist_ok=True)
    out=OUT/name;out.mkdir()
    owner='bart110-'+name
    command=['docker','run','--detach','--name',owner,'--memory=12g','--memory-swap=12g',
             '--user',str(os.getuid())+':'+str(os.getgid()),
             '--cpus=3','--pids-limit=1024','--cap-drop=ALL','--security-opt=no-new-privileges',
             '--network=bridge' if network else '--network=none',
             '-v',str(environment)+':/environment',
             '-v',str(P)+':/packet:ro','-v',str(work)+':/work',
             '-v',str(W/'hook-repos')+':/hook-repos:ro',
             '-v',str(W/'wheels')+':/wheels:ro','-v',str(W/'docs-inputs')+':/docs-inputs:ro',
             '-v',str(out)+':/out',M['images'][version],
             'python','/packet/inside.py',mode,version,linker]
    run(command)
    owned.append(owner)
    state=None
    while time.monotonic()<END:
        state=json.loads(subprocess.check_output(['docker','inspect',owner]))[0]['State']
        if not state['Running']:
            break
        if shutil.disk_usage(W).free < 2*1024**3 or os.statvfs(W).f_favail<20000:
            raise RuntimeError('LIVE_DISK_STOP')
        time.sleep(1)
    if state is None or state['Running']:
        raise RuntimeError('GLOBAL_DEADLINE')
    with (out/'container.log').open('wb') as f:
        subprocess.run(['docker','logs',owner],stdout=f,stderr=subprocess.STDOUT,check=True)
    (out/'state.json').write_text(json.dumps(state,indent=2))
    if state['OOMKilled'] or state['ExitCode']!=0:
        result['cases'].append({'name':name,'state':state,'classification':'OOM_KILLED' if state['OOMKilled'] else 'CONTAINER_FAILED'})
        raise RuntimeError('CONTAINER_TERMINAL:'+name)
    if not (out/'result.json').is_file():
        result['cases'].append({'name':name,'state':state,'classification':'RESULT_MISSING'})
        raise RuntimeError('RESULT_MISSING:'+name)
    data=json.loads((out/'result.json').read_text())
    result['cases'].append({'name':name,'state':state,'result':data})
    if state['ExitCode']!=0 or state['OOMKilled'] or not data['pass']:
        raise RuntimeError('CASE_FAILED:'+name)
    if data['memory_peak_bytes'] is None or data['memory_peak_bytes'] > 9*1024**3:
        raise RuntimeError('MEASURED_HEADROOM_FAILED:'+name)

try:
    os.environ['GIT_TERMINAL_PROMPT']='0'
    parent=subprocess.check_output(['git','rev-parse','HEAD^'],cwd=ROOT).decode().strip()
    if parent!=M['base']:raise RuntimeError('DIAGNOSTIC_PARENT')
    diff=subprocess.check_output(['git','diff','--name-status',M['base'],'HEAD'],cwd=ROOT).decode().splitlines()
    for line in diff:
        status,path=line.split('\t',1)
        if status!='A' or not (path.startswith('.validation/bart110/') or path=='.github/workflows/bart110-validation.yml'):
            raise RuntimeError('DIAGNOSTIC_SCOPE')
    mode=subprocess.check_output(['git','ls-tree','HEAD','.validation/bart110/bin/wget'],cwd=ROOT).decode().split()[0]
    if mode!='100755':raise RuntimeError('SHIM_GIT_MODE')
    if os.uname().machine!='aarch64':
        raise RuntimeError('HOST_ARCH')
    if shutil.disk_usage(W).free < 12*1024**3 or os.statvfs(W).f_favail<150000:
        raise RuntimeError('HOST_DISK_ADMISSION')
    if os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES') < 15*1024**3:
        raise RuntimeError('HOST_MEMORY_ADMISSION')
    archive=W/'source.tar'
    with archive.open('wb') as f:
        subprocess.run(['git','archive',M['base']],cwd=ROOT,stdout=f,check=True,timeout=30)
    if archive.stat().st_size>32*1024**2:
        raise RuntimeError('SOURCE_ARCHIVE_CAP')
    (W/'pristine-source').mkdir()
    (W/'cases').mkdir()
    with tarfile.open(archive) as t:
        t.extractall(W/'pristine-source',filter='data')
    (W/'wheels').mkdir();(W/'docs-inputs').mkdir()
    expansion=0
    for a in M['artifacts']:
        if not a['url'].startswith('https://files.pythonhosted.org/'):
            raise RuntimeError('UNDECLARED_ARTIFACT_HOST')
        count=fetch(a['url'],W/'wheels'/a['filename'],a.get('compressed_bytes') or a['max_bytes'],a['sha256'])
        if a.get('compressed_bytes') is not None and count!=a['compressed_bytes']:
            raise RuntimeError('ARTIFACT_SIZE')
        with zipfile.ZipFile(W/'wheels'/a['filename']) as z:
            expanded=sum(i.file_size for i in z.infolist())
        if expanded>(a.get('expanded_bytes') or a['expanded_max_bytes']):
            raise RuntimeError('ARTIFACT_EXPANSION')
        expansion+=expanded
        if expansion>M['artifact_expansion_cap']:raise RuntimeError('TOTAL_EXPANSION')
    for item in M['docs_inputs']:
        folder='examples/' if item['name']=='references.bib' else 'examples/bart/'
        url='https://raw.githubusercontent.com/pymc-devs/pymc-examples/'+M['docs_commit']+'/'+folder+item['name']
        if fetch(url,W/'docs-inputs'/item['name'],item['bytes'],git_oid=item['oid'])!=item['bytes']:
            raise RuntimeError('DOC_INPUT_SIZE')
    (W/'hook-repos').mkdir()
    hook_urls={'ruff':'astral-sh/ruff-pre-commit', 'mypy':'pre-commit/mirrors-mypy', 'hooks':'pre-commit/pre-commit-hooks'}
    for key, repo in hook_urls.items():
        path=W/'hook-repos'/key
        run(['git','init','--bare','--quiet',str(path)])
        run(['git','-C',str(path),'fetch','--depth=1','https://github.com/'+repo+'.git',M['hook_commits'][key]],timeout=60)
        actual=subprocess.check_output(['git','-C',str(path),'rev-parse','FETCH_HEAD']).decode().strip()
        if actual!=M['hook_commits'][key] or sum(f.stat().st_size for f in path.rglob('*') if f.is_file())>16*1024**2:
            raise RuntimeError('HOOK_INPUT_IDENTITY_OR_OBJECT_SIZE')
        run(['git','-C',str(path),'update-ref','refs/tags/bart110-pin',M['hook_commits'][key]])
    for image in M['images'].values():
        run(['docker','pull','--platform=linux/arm64',image],timeout=180)
    case('baseline','baseline','3.12','cvm',False)
    for version in ['3.12','3.13','3.14']:
        for linker in ['cvm','numba']:
            case('py'+version+'-'+linker,'test',version,linker,True)
    before=json.loads((OUT/'baseline/plots/artists.json').read_text())
    after=json.loads((OUT/'py3.12-cvm/plots/artists.json').read_text())
    for name, old_axes in before.items():
        new_axes=after[name]
        if len(old_axes)!=len(new_axes):raise RuntimeError('PLOT_AXIS_COUNT')
        for old_axis,new_axis in zip(old_axes,new_axes,strict=True):
            if old_axis['xlabel']!=new_axis['xlabel']:raise RuntimeError('PLOT_LABEL')
            if len(old_axis['lines'])!=len(new_axis['lines']):raise RuntimeError('PLOT_ARTIST_COUNT')
            for index,(old,new) in enumerate(zip(old_axis['lines'],new_axis['lines'],strict=True)):
                if not all(math.isfinite(v) for v in new['y']):raise RuntimeError('NONFINITE_PLOT')
                if index==0 or old_axis['xlabel']!='X_2':
                    if old!=new:raise RuntimeError('PRESERVATION_PLOT_DELTA')
                else:
                    order=sorted(range(len(old['x'])),key=lambda i:old['x'][i])
                    if new['x']!=[old['x'][i] for i in order] or new['y']!=[old['y'][i] for i in order]:
                        raise RuntimeError('DISCRETE_PREDICTION_DELTA')
                    if new['linestyle']!='--' or any(old[k]!=new[k] for k in ['marker','color','alpha']):
                        raise RuntimeError('DISCRETE_STYLE')
    case('finish','finish','3.13','cvm',True)
    case('docs','docs','3.12','cvm',True,network=True)
    result['pass']=True
except BaseException:
    result['error']=traceback.format_exc()
    raise
finally:
    for owner in owned:
        try:
            subprocess.run(['docker','stop','--time=10',owner],stdout=subprocess.DEVNULL,timeout=20,check=True)
        except BaseException as ex:
            result.setdefault('stop_errors',[]).append({'owner':owner,'error':str(ex)});result['pass']=False
    result.update(end=time.time(),payload_bytes_current_attempt=transferred-M['prior_attempt']['actual_payload_bytes'],payload_bytes_cumulative=transferred,owned_containers=owned)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'validation_pass':result['pass'],'cases':len(result['cases']),'evidence':str(OUT)}))

if not result["pass"]:
    sys.exit(1)
