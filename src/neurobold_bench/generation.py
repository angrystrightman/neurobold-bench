"""Six portable adapters. Import/configure never starts a simulation."""
from dataclasses import asdict
import hashlib
import sys
from time import perf_counter
import numpy as np
from .config import ROOT, timing
from .io import array_digest
from .observation import standardize


def seed_for(seed, n, purpose, topology=None):
    labels = {'initial': 11, 'process': 12, 'observation': 13, 'delay': 14}
    entropy = [seed, n, labels[purpose]]
    if topology is not None:
        entropy.append(['S1_random_dag', 'S2_chain_amplify', 'S3_common_cause', 'S4_bidirectional', 'S5_hub_dominant'].index(topology))
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def topology_data(condition):
    sys.path.insert(0, str(ROOT / 'vendor'))
    from topology import build_topology
    topo = build_topology(condition['topology'], condition['n'], condition['seed'])
    raw = topo.raw_W_target_source
    meta = asdict(topo)
    meta.pop('raw_W_target_source')
    return {'raw_weights': raw, 'weights': topo.normalized_W_target_source(),
            'gt': raw.T != 0}, meta


def configure_tvb(cfg, p):
    from tvb.datatypes import connectivity, equations
    from tvb.simulator import coupling, integrators, monitors, noise, simulator
    from tvb.simulator.models.oscillator import Generic2dOscillator
    from tvb.simulator.models.wong_wang import ReducedWongWang
    from tvb.simulator.models.wong_wang_exc_inh import ReducedWongWangExcInh
    from tvb.simulator.models.wilson_cowan import WilsonCowan
    arrays, meta = topology_data(p)
    n, dt = p['n'], cfg['dt_s'] * 1000
    seeds = {s: seed_for(p['seed'], n, s, p['topology'] if s == 'delay' else None)
             for s in ('initial', 'process', 'observation', 'delay')}
    mask = arrays['weights'] != 0
    delay = np.zeros((n, n))
    delay[mask] = np.random.default_rng(seeds['delay']).choice(cfg['requested_delays_ms'], int(mask.sum()))
    conn = connectivity.Connectivity(weights=arrays['weights'].copy(),
        tract_lengths=delay * cfg['speed_mm_per_ms'], speed=np.array([cfg['speed_mm_per_ms']]),
        centres=np.zeros((n, 3)), region_labels=np.array([f'n{i}' for i in range(n)]))
    conn.configure()
    conn.set_idelays(dt)
    cls = {'generic2d': Generic2dOscillator, 'rww': ReducedWongWang,
           'rww_ei': ReducedWongWangExcInh, 'wilson_cowan': WilsonCowan}[p['model']]
    local = cls(**{k: np.array([v]) for k, v in cfg['parameters'].items()},
                variables_of_interest=[cfg['bold_drive']])
    state_n = len(cfg['state_order'])
    equilibrium = None
    if p['model'] == 'generic2d':
        rng = np.random.default_rng(seeds['initial'])
        state = np.stack((rng.uniform(-.25, -.15, n), rng.uniform(-.15, .15, n)))[:, :, None]
        history = np.repeat(state[None], conn.horizon, axis=0)
    elif p['model'] == 'wilson_cowan':
        from scipy.optimize import root
        def derivative(x):
            return local.dfun(np.array(x)[:, None, None], np.zeros((2, 1, 1)))[:, 0, 0]
        solution = root(derivative, [.17, .06], tol=1e-11)
        residual = float(abs(derivative(solution.x)).max())
        if not solution.success or residual > 1e-10:
            raise ValueError(f'equilibrium solve failed: {solution.message}, residual={residual}')
        history = np.broadcast_to(solution.x[None, :, None, None], (conn.horizon, 2, n, 1)).copy()
        equilibrium = {'value': solution.x, 'residual': residual, 'message': str(solution.message)}
    else:
        history = local.initial(dt, (conn.horizon, state_n, n, 1), rng=np.random.RandomState(seeds['initial']))
    process = noise.Additive(nsig=np.array(cfg['nsig']), ntau=0., random_stream=np.random.RandomState(seeds['process']))
    bold = monitors.Bold(period=cfg['output_interval_s'] * 1000, hrf_length=cfg['hrf_length_ms'],
        variables_of_interest=np.array([0]), hrf_kernel=equations.FirstOrderVolterra(parameters=cfg['hrf_parameters']))
    integrator = getattr(integrators, cfg['integrator'])(dt=dt, noise=process)
    sim = simulator.Simulator(model=local, connectivity=conn,
        coupling=coupling.Linear(a=np.array([p['coupling']]), b=np.array([0.])), integrator=integrator,
        initial_conditions=history.copy(), monitors=(bold,), simulation_length=timing(cfg)['total_nominal_s'] * 1000).configure()
    sim.history.buffer = np.roll(sim.history.buffer, -sim.current_step, axis=0)
    sim.current_step = 0
    np.testing.assert_array_equal(sim.current_state, history[-1])
    np.testing.assert_array_equal(conn.weights, arrays['weights'])
    if (bold._interim_istep, bold.istep, bold._stock_steps) != (2, 250, 5000):
        raise ValueError('native Bold time grid changed')
    if cfg['native_bounds'] is not None:
        np.testing.assert_array_equal(integrator.state_variable_boundaries, cfg['native_bounds'])
    elif integrator.state_variable_boundaries is not None:
        raise ValueError('unexpected model bounds')
    arrays.update(requested_delays_ms=delay, tract_lengths=conn.tract_lengths,
        delay_steps=conn.idelays.copy(), actual_delays_ms=conn.idelays * dt,
        initial_history=history, actual_history_weights=sim.history.weights.copy(),
        hrf=bold.hemodynamic_response_function.copy(), hrf_time_s=bold._stock_time.copy())
    return sim, arrays, {'topology': meta, 'seed_map': seeds, 'equilibrium': equilibrium,
                        'native_boundaries': cfg['native_bounds'], 'state_order': cfg['state_order']}


def generate_tvb(cfg, p, stage, storage):
    started = perf_counter()
    sim, arrays, info = configure_tvb(cfg, p)
    configured = perf_counter()
    n, states, steps = p['n'], len(cfg['state_order']), timing(cfg)['updates']
    bold = sim.monitors[0]
    full = None
    if storage == 'full':
        import h5py
        full = h5py.File(stage / 'full_state.h5', 'x')
        for name in ['states', 'noise_driver']:
            full.create_dataset(name, (steps, states, n), dtype='f8', chunks=(min(1000, steps), states, n), compression='gzip')
        full.attrs['axes'] = 'step,state,node'
        full.attrs['dt_s'] = cfg['dt_s']
        full.attrs['noise_driver_definition'] = 'native noise.generate before integrator scaling; NOT final state kick'
    state_hash, noise_hash = hashlib.sha256(), hashlib.sha256()
    state_min, state_max = np.full((states, n), np.inf), np.full((states, n), -np.inf)
    state_sum, state_square = np.zeros((states, n)), np.zeros((states, n))
    lower, upper = np.zeros((states, n), dtype=int), np.zeros((states, n), dtype=int)
    counter = {'steps': 0, 'noise_draws': 0, 'boundary_calls': 0, 'mean_check_max_error': 0.}
    times, values, state_at_frames, preview = [], [], [], []
    interim = np.zeros((2, n))
    source_hash = hashlib.sha256()
    native_generate, native_monitor = sim.integrator.noise.generate, sim._loop_monitor_output
    native_bound = sim.integrator.integration_bound_and_clamp

    def record_noise(shape):
        x = native_generate(shape)
        v = np.ascontiguousarray(x[:, :, 0])
        noise_hash.update(v.tobytes())
        if full is not None:
            full['noise_driver'][counter['noise_draws']] = v
        counter['noise_draws'] += 1
        return x

    def audit_bound(x):
        if not np.isfinite(x).all():
            raise ValueError('NONFINITE pre-bound state')
        if cfg['native_bounds'] is not None:
            lower[:] += x[:, :, 0] < 0
            upper[:] += x[:, :, 0] > 1
        elif np.max(abs(x)) > cfg['max_abs_state']:
            raise ValueError('BOUND_EXCEEDED (not proof of mathematical divergence)')
        counter['boundary_calls'] += 1
        return native_bound(x)

    def record_monitor(step, state, node_coupling):
        if step != counter['steps'] + 1:
            raise ValueError('integration step sequence changed')
        v = np.ascontiguousarray(state[:, :, 0])
        if not np.isfinite(v).all():
            raise ValueError('NONFINITE accepted state')
        state_hash.update(v.tobytes())
        state_min[:] = np.minimum(state_min, v)
        state_max[:] = np.maximum(state_max, v)
        state_sum[:] += v
        state_square[:] += v ** 2
        if full is not None:
            full['states'][step - 1] = v
        if step <= 250:
            preview.append(v.copy())
        counter['steps'] = step
        interim[(step - 1) % 2] = v[0]
        result = native_monitor(step, state, node_coupling)
        if step % 2 == 0:
            mean = bold._stock[(step // 2 % bold._stock_steps) - 1, 0, :, 0]
            err = float(abs(mean - interim.mean(axis=0)).max())
            counter['mean_check_max_error'] = max(counter['mean_check_max_error'], err)
            source_hash.update(np.ascontiguousarray(mean).tobytes())
            if err > 1e-12:
                raise ValueError('native pre-HRF averaging mismatch')
        if step % bold.istep == 0:
            state_at_frames.append(v.copy())
        return result

    sim.integrator.noise.generate = record_noise
    sim.integrator.integration_bound_and_clamp = audit_bound
    sim._loop_monitor_output = record_monitor
    error = None
    try:
        for output in sim(n_steps=steps):
            if output[0] is not None:
                t, y = output[0]
                times.append(t / 1000.)
                values.append(y[0, :, 0].copy())
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        if full is not None:
            full.attrs['completed_steps'] = counter['steps']
            full.attrs['noise_draws'] = counter['noise_draws']
            full.close()
    finished = perf_counter()
    time = np.asarray(times)
    signal = np.asarray(values).reshape(-1, n)
    retain = time > cfg['burn_s']
    arrays.update(bold_full=signal, time_full_s=time, bold_clean=signal[retain],
        time_s=time[retain] - cfg['burn_s'], state_snapshot_at_bold_frames=np.asarray(state_at_frames),
        state_preview_first_250_steps=np.asarray(preview), state_min=state_min, state_max=state_max)
    count = max(counter['steps'], 1)
    info.update(counter, error=error, state_sha256=state_hash.hexdigest(), process_driver_sha256=noise_hash.hexdigest(),
        pre_hrf_sha256=source_hash.hexdigest(), state_mean=state_sum / count,
        state_variance=np.maximum(0, state_square / count - (state_sum / count) ** 2),
        lower_boundary_excursions=lower, upper_boundary_excursions=upper,
        configure_seconds=configured - started, integrate_collect_seconds=finished - configured,
        generation_seconds=finished - started, storage=storage,
        prefix_available=True, replay_performed=False)
    if error is None and (counter['steps'] != steps or counter['noise_draws'] != steps or len(time) != timing(cfg)['full_frames']):
        info['error'] = 'step/noise/frame count mismatch'
    if info['error'] is None and not np.array_equal(time, np.arange(1, len(time) + 1) * cfg['output_interval_s']):
        info['error'] = 'native monitor time mismatch'
    info['status'] = 'completed' if info['error'] is None else 'invalid'
    return arrays, info


def configure_plrnn(cfg, p):
    sys.path.insert(0, str(ROOT / 'vendor/plrnn'))
    from plrnn_signal.config import GeneratorConfig, PLRNNDynamics, SimulationSpec, BoldObservation
    arrays, meta = topology_data(p)
    n, time = p['n'], timing(cfg)
    W = .25 * p['coupling'] * arrays['weights']
    pars = cfg['parameters']
    self_matrix = pars['A_diagonal'] * np.eye(n)
    covariance = pars['Sigma_diagonal'] * np.eye(n)
    config = GeneratorConfig(schema_version='1.1', dynamics=PLRNNDynamics(mu0=np.full(n, pars['mu0']),
        A=self_matrix, W=W, h=np.full(n, pars['h']), C=np.zeros((n, pars['input_dimension'])),
        Sigma=covariance, activation=pars['activation']),
        simulation=SimulationSpec(steps=cfg['frames'], burn_in=time['burn_frames'], trials=1,
            seed=p['seed'], max_abs_state=cfg['max_abs_state']),
        observation=BoldObservation(B=np.eye(n), Gamma=np.zeros((n, n)), tr=cfg['output_interval_s'], J=np.zeros((n, 0)),
            nuisance=np.zeros((1, time['full_frames'], 0))))
    arrays.update(W_target_source=W, A_diagonal=self_matrix, process_covariance=covariance)
    return config, arrays, meta


def generate_plrnn(cfg, p):
    config, arrays, meta = configure_plrnn(cfg, p)
    from plrnn_signal.simulation import simulate
    time = timing(cfg)
    start = perf_counter()
    result = simulate(config)
    elapsed = perf_counter() - start
    arrays.update({'core_' + k: v for k, v in result.arrays().items()})
    if result.signal is not None:
        arrays.update(bold_full=result.signal[0], bold_clean=result.signal[0, time['burn_frames']:],
            time_full_s=np.arange(result.signal.shape[1]) * cfg['output_interval_s'],
            time_s=np.arange(max(0, result.signal.shape[1] - time['burn_frames'])) * cfg['output_interval_s'])
    return arrays, {'status': 'completed' if result.status == 'completed' else 'invalid',
        'error': result.stop_reason, 'failed_step': result.failed_step, 'topology': meta,
        'generation_seconds': elapsed, 'configuration': config.model_dump(mode='json'),
        'relu_active_fraction': (result.latent_state > 0).mean(axis=(0, 1)),
        'all_relu_on_spectral_radius': float(max(abs(np.linalg.eigvals(arrays['A_diagonal'] + arrays['W_target_source']))))}


def generate_ou(cfg, p):
    sys.path.insert(0, str(ROOT / 'vendor/ou'))
    from dccov_signalgen.benchmark_worker import generate_bold_bundle
    arrays, meta = topology_data(p)
    n = p['n']
    lam, q = cfg['parameters']['lambda'], cfg['parameters']['q']
    A = -lam * np.eye(n) + lam * p['coupling'] * arrays['weights']
    margin = -float(np.linalg.eigvals(A).real.max())
    if margin <= 0:
        return {**arrays, 'A': A}, {'status': 'invalid', 'error': 'UNSTABLE_DRIFT', 'stability_margin_per_s': margin, 'topology': meta, 'generation_seconds': 0.}
    start = perf_counter()
    result = generate_bold_bundle(A=A, process_covariance=q * np.eye(n), frames=cfg['frames'], seed=p['seed'],
        burn_in_steps=timing(cfg)['burn_frames'], max_abs_state=cfg['max_abs_state'])
    elapsed = perf_counter() - start
    arrays.update({k: v for k, v in result.items() if isinstance(v, np.ndarray)})
    arrays.update(bold_full=result['bold_noiseless_full'][0], bold_clean=result['bold_noiseless'][0],
        time_full_s=result['time_internal_full_s'], time_s=result['time_bold_s'], noise_base=result['noise_base'][0])
    return arrays, {'status': 'completed', 'error': None, 'generation_seconds': elapsed,
        'stability_margin_per_s': margin, 'topology': meta, 'seed_map': result['seed_map'],
        'lyapunov_residual': result['lyapunov_residual'], 'entropy_production': result['entropy_production']}


def generate(cfg, p, stage, storage='light'):
    start = perf_counter()
    if cfg['engine'] == 'tvb':
        arrays, info = generate_tvb(cfg, p, stage, storage)
    else:
        arrays, info = (generate_plrnn if cfg['engine'] == 'plrnn' else generate_ou)(cfg, p)
    info['adapter_total_seconds'] = perf_counter() - start
    info['time_contract'] = timing(cfg)
    info['replay_performed'] = False
    if info['status'] == 'completed':
        y = arrays['bold_clean']
        if y.shape != (cfg['frames'], p['n']) or not np.isfinite(y).all():
            raise ValueError('BOLD finite/shape contract')
        try:
            stats = standardize(y)
        except ValueError as exc:
            info.update(status='invalid', error=str(exc))
            return arrays, info
        if 'noise_base' not in arrays:
            seed = seed_for(p['seed'], p['n'], 'observation')
            arrays['noise_base'] = np.random.default_rng(seed).normal(size=y.shape)
            info['observation_seed'] = seed
        info['quality'] = {'variance': stats['std'] ** 2, 'range': np.ptp(y, axis=0),
            'minimum': y.min(0), 'maximum': y.max(0), 'half_mean_difference': y[len(y)//2:].mean(0) - y[:len(y)//2].mean(0),
            'burn_in_is_not_stationarity_proof': True, 'bold_sha256': array_digest(y)}
    return arrays, info
