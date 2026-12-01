"""Break-even of the 48-ply table, ALL measured on one machine (Fable v4, N12): fixed cost
(table construction, weighted tables of the four DGA orientations, beta calibration) against
the saving per candidate between the rejection generator of the design campaign (gen_guided, pbias 0.6) and the
weighted Draw that replaces it. Writes breakeven_48.json. Usage: python3 measure_breakeven.py [n_rej]"""
import json, platform, random, sys, time
from heuristics_b import Spec, Language, Weighted, calibrate_beta, gen_guided, DGA_SEEDS, HERE

N, n_rej = 48, int(sys.argv[1]) if len(sys.argv) > 1 else 40
setup = json.load(open(HERE / 'b_setup.json'))
out = dict(machine=platform.node(), cpu=platform.processor(), python=platform.python_version(), N=N,
           n_rej_per_pref=n_rej, rows=[])
# per alphabet: time the fixed costs, then the per-candidate cost of both generators
for a, alpha in (('S4', (0, 45, -45, 90)), ('S8', (0, 30, -30, 45, -45, 60, -60, 90))):
    rng = random.Random(1)
    # table construction
    t = time.perf_counter(); L = Language.build(Spec(alpha, N)); L.g = None; t_table = time.perf_counter() - t
    betas = {tuple(c['pref'] or ()): c['beta'] for c in setup['calib']
             if c['alpha'] == a and c['N'] == N and c['gen'] == 'dga'}
    # weighted tables of the DGA orientations
    t = time.perf_counter(); W = {p: Weighted(L, list(p), betas.get(p, 0.0)) for p in map(lambda q: tuple(q or ()), DGA_SEEDS)}
    t_weights = time.perf_counter() - t
    # beta calibration
    t = time.perf_counter()
    for c in setup['calib']:
        if c['alpha'] == a and c['N'] == N and c['gen'] == 'dga' and c['pref']:
            calibrate_beta(L, c['pref'], c['target'], rng)
    t_calib = time.perf_counter() - t
    # rejection generator against weighted draw, same prefixes
    t_rej, t_draw, k = 0.0, 0.0, 0
    for pref in DGA_SEEDS:
        for _ in range(n_rej):
            t = time.perf_counter(); full = None
            while full is None:
                full = gen_guided(list(alpha), N, rng, prefer=pref, pbias=0.6 if pref else 0.0)
            t_rej += time.perf_counter() - t
            t = time.perf_counter(); W[tuple(pref or ())].draw(rng); t_draw += time.perf_counter() - t
            k += 1
    # break-even in candidates for each fixed-cost level
    r = dict(alpha=a, t_table=t_table, t_weights=t_weights, t_calib=t_calib,
             ms_rej=1000 * t_rej / k, ms_draw=1000 * t_draw / k)
    gain = (r['ms_rej'] - r['ms_draw']) / 1000
    r['breakeven_table'] = t_table / gain
    r['breakeven_table_weights'] = (t_table + t_weights) / gain
    r['breakeven_all'] = (t_table + t_weights + t_calib) / gain
    out['rows'].append(r); print({k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in r.items()}, flush=True)
# write the measurements
json.dump(out, open(HERE / 'breakeven_48.json', 'w'), indent=1)
