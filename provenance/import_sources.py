"""One-time source freezing utility, NOT a runtime dependency.

Usage (maintainer only): python3.11 provenance/import_sources.py ORIGINAL_ROOT
Refuses an existing inventory. Copies no virtual environments or experiments.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tomllib

ROOT=Path(__file__).resolve().parents[1]

def main(origin):
    output=ROOT/'provenance/sources.json'
    if output.exists(): raise FileExistsError(output)
    base=Path(origin).resolve()
    repro=base/'reproduction_signal_generation'
    packs=repro/'coworker/liuxiang/Q5_results/main_result_packs'
    pl=packs/'PLRNN-BOLD/code'
    ou=packs/'dCCov_rsfMRI/code/signalgen'
    tvb=repro/'code/Q4/TVB_REGION_RAW'
    copied=[];protected=[]
    def freeze(src,dst):
        dst=ROOT/dst
        if dst.exists(): raise FileExistsError(dst)
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
        digest=hashlib.sha256(dst.read_bytes()).hexdigest()
        copied.append(dict(source=str(src),destination=str(dst.relative_to(ROOT)),sha256=digest))
    for name,source in [('plrnn',pl/'src/plrnn_signal'),('ou',ou/'src/dccov_signalgen')]:
        for p in sorted(source.rglob('*')):
            if p.is_file() and (p.suffix=='.py' or p.suffix=='.npz') and '__pycache__' not in p.parts:
                freeze(p,Path('vendor')/name/source.name/p.relative_to(source))
    freeze(pl/'LICENSE','vendor/plrnn/LICENSE')
    freeze(ou.parent/'LICENSE','vendor/ou/LICENSE')
    freeze(tvb/'LICENSE','vendor/tvb/LICENSE')
    freeze(pl/'LICENSE','LICENSE')
    freeze(tvb/'src/tvb_region_raw/topology.py','vendor/topology.py')
    frozen_methods=tvb/'benchmarks/neurocausalbench/src/dccov_neurocausalbench'
    for name in ('methods.py','evaluation.py','models.py'):
        freeze(frozen_methods/name,Path('provenance/reference-methods')/name)
    locks={
        'plrnn':base/'.worktrees/plrnn-bold-neurocausalbench-phase-d/benchmarks/neurocausalbench/uv.lock',
        'ou':ou/'uv.lock', 'tvb':tvb/'uv.lock',
        'methods':tvb/'benchmarks/neurocausalbench/uv.lock'}
    dependencies={
        'plrnn':['numpy','scipy','matplotlib','pydantic','pyyaml'],
        'ou':['numpy','scipy','matplotlib','h5py','pydantic','pyyaml'],
        'tvb':['numpy','scipy','matplotlib','numba','h5py','pydantic','pyyaml','tvb-library'],
        'methods':['numpy','scipy','matplotlib','pandas','scikit-learn','causal-learn','lingam','dagma','statsmodels','pyinform']}
    for env,lock in locks.items():
        freeze(lock,Path('provenance/original-locks')/(env+'.lock'))
        text=lock.read_text(); packages=tomllib.loads(text)['package']; byname={p['name']:p for p in packages}
        selected=set();todo=list(dependencies[env])+['pytest']
        while todo:
            name=todo.pop()
            if name in selected:continue
            package=byname.get(name)
            if package is None: raise ValueError('missing locked dependency '+name)
            selected.add(name)
            todo.extend(d['name'] for d in package.get('dependencies',[]))
            for group in package.get('optional-dependencies',{}).values():
                todo.extend(d['name'] for d in group)
        pinned=[];constraints=[]
        for name in sorted(selected):
            p=byname[name]
            if name=='tvb-library':pinned.append('tvb-library')
            else:
                constraints.append(f'{name}=={p["version"]}')
                if name in dependencies[env] or name=='pytest':pinned.append(f'{name}=={p["version"]}')
        doc='[project]\nname = "neurobold-'+env+'-env"\nversion = "0.1.0"\nrequires-python = "==3.11.*"\ndependencies = '+json.dumps(pinned,indent=2)+'\n\n[tool.uv]\npackage = false\nconstraint-dependencies = '+json.dumps(constraints,indent=2)+'\n'
        if env=='tvb':
            doc+='\n[tool.uv.sources]\ntvb-library = {url = "https://github.com/the-virtual-brain/tvb-root/archive/fe9e4d4c65b5a5ec85ae802b66e560e808450556.tar.gz", subdirectory = "tvb_library"}\n'
        directory=ROOT/'environments'/env;directory.mkdir(parents=True)
        (directory/'pyproject.toml').write_text(doc)
        (directory/'expected.json').write_text(json.dumps({n:byname[n]['version'] for n in sorted(selected)},indent=2)+'\n')
        # Seed resolution with immutable original package records. uv regenerates
        # root metadata against the new exact-version project, not the old paths.
        chunks=text.split('[[package]]')
        kept=[]
        for chunk in chunks[1:]:
            name=tomllib.loads('[[package]]'+chunk)['package'][0]['name']
            if name in selected: kept.append('[[package]]'+chunk)
        (directory/'uv.lock').write_text(chunks[0]+''.join(kept))
    inputs=[pl/'pyproject.toml',ou/'pyproject.toml',tvb/'pyproject.toml',
        repro/'reports/2026-12-16-plrnn-ou-short-burnin-pilot/pilot.py',
        repro/'reports/2026-12-16-plrnn-ou-short-burnin-pilot/REPORT.md']
    for d in ('bold_slow_recipe_pilot','bold_slow_duration_ablation','rww_bold_granger_pilot','rww_bold_closed_loop','rww_ei_bold_granger_pilot','rww_ei_bold_closed_loop','wilson_cowan_bold_granger_pilot','wilson_cowan_bold_closed_loop'):
        inputs.extend(sorted((tvb/'experiments'/d).glob('*.py')))
    inputs.extend(sorted((tvb/'src').rglob('*.py')))
    for p in sorted(set(inputs)):
        protected.append(dict(source=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    output.write_text(json.dumps(dict(copied_files=copied,protected_inputs=protected,
        source_commits={'plrnn':'f42ae05b017225deedf911e663d3f96cff8578a8','ou':'0ca1acc7506a027cdab8f36a093abda5c94f6676','tvb_project_base':'bbfa64d90410f729d47ceab6017493cbca3b127c','tvb_upstream':'fe9e4d4c65b5a5ec85ae802b66e560e808450556'},
        note='Historical experiment files may be untracked: file hashes, not base commit alone, identify their content. Original paths are provenance only. No original artifact mutation.'),indent=2)+'\n')
    print(json.dumps(dict(copied=len(copied),protected=len(protected))))

if __name__=='__main__':main(sys.argv[1])
