"""Configuration expansion only: never import a simulator or causal backend."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ('plrnn','ou','generic2d','rww','rww_ei','wilson_cowan')
METHODS = ('pc','lingam','dagma','granger','transfer_entropy')


def model_config(name):
    if name not in MODELS:
        raise ValueError('unknown model: '+str(name))
    data = json.loads((ROOT/'configs/models.json').read_text())
    own = data['models'][name]
    value = {**data['common'], **(data['tvb'] if own['engine']=='tvb' else {}), **own, 'model':name}
    return copy.deepcopy(value)


def timing(cfg):
    interval = cfg['output_interval_s']
    burn_frames = round(cfg['burn_s']/interval)
    if abs(burn_frames*interval-cfg['burn_s']) > 1e-10:
        raise ValueError('burn-in must be an integer number of output intervals')
    full = burn_frames+cfg['frames']
    analysis = cfg['frames']*interval
    total = cfg['burn_s']+analysis
    updates = round(total/cfg['dt_s']) if cfg['engine']=='tvb' else full-1
    return dict(full_frames=full,burn_frames=burn_frames,analysis_frames=cfg['frames'],
                output_interval_s=interval,burn_s=cfg['burn_s'],analysis_s=analysis,total_nominal_s=total,updates=updates,
                initial_sample_included=cfg['engine']!='tvb')


def build_grid(profile, models):
    if profile not in ('smoke','grid') or not models or len(set(models))!=len(models) or any(m not in MODELS for m in models):
        raise ValueError('unknown profile/model or duplicate/empty model selection')
    result=[]
    for model in models:
        cfg=model_config(model)
        ts=['S2_chain_amplify'] if profile=='smoke' else cfg['topologies']
        ss=[20260625] if profile=='smoke' else cfg['seeds']
        cs=[cfg['couplings'][1]] if profile=='smoke' else cfg['couplings']
        for topology in ts:
            for seed in ss:
                for coupling in cs:
                    ident=f'{model}-N{cfg["n"]}-{topology}-s{seed}-{cfg["coupling_name"]}{coupling:g}'
                    result.append(dict(id=ident,model=model,n=cfg['n'],topology=topology,seed=seed,coupling=coupling))
    return result


def observation_grid(parents):
    return [{**p,'parent_id':p['id'],'id':p['id']+'-'+noise,'noise':noise}
            for p in parents for noise in model_config(p['model'])['noises']]
