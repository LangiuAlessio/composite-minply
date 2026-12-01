"""W2 and W3 of revision_2026-11/PREREG_REVISION_2026-11-16.md.

W2: delamination index Q of the six delivered designs and of the two LP laminates (46 and 52 plies) on solid meshes
    (nx, ny) and averaging distances D0; the band is max(1, floor(D0/dy)) rows, as in fe/interlaminar.py.
W3: first frequency of the same eight laminates on five shell meshes, and at the campaign mesh with E1, E2, G12,
    density and ply thickness moved by -5 % and +5 %, one at a time.
Every solve is recorded; a failed solve is recorded as an error, never as a value.
    CCX_BIN=... nice -n 19 python revision_sensitivity.py w2|w3 NPROC
Output: revision_runs/w2_<host>.jsonl, revision_runs/w3_<host>.jsonl (resumable).
"""
import json, multiprocessing as mp, os, platform, subprocess, sys, tempfile, shutil
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'experiments'))
from recover_b import DELIVERED
from optimisers import constrained_search as CS
from fe import interlaminar as IL
from fe.reference_cases import _parse_freqs
from fe.ccx_bin import CCX

# the six delivered laminates plus the two LP-rounded ones
LAMS = {f'{a}|{c}': h for (a, c), h in DELIVERED.items()}
_lp = json.loads((HERE / 'screen_lpv.json').read_text())
LAMS['LP46|S8|c1_axial'] = _lp['S8|c1_axial']['half']
LAMS['LP52|S8|c3_combo'] = _lp['S8|c3_combo']['half']
OUTDIR = HERE / 'revision_runs'

W2_MESH = [(20, 10), (20, 25), (40, 25), (20, 50), (40, 50)]
W2_D0 = [2.0, 4.0, 6.0]
W2_TIMEOUT = int(os.environ.get('W2_TIMEOUT', 7200))   # 40x50 solid: >900 s, ~12 GB
W2_SOLVER = os.environ.get('W2_SOLVER') or None             # e.g. ITERATIVE CHOLESKY (SPOOLES segfaults at 40x25)
W2_BIG = 1500                                           # nx*ny above this: run with W2_BIG_NPROC (default 1)
W3_MESH = [(10, 5), (20, 10), (40, 20), (60, 30), (80, 40)]
W3_PERT = [('E1', 0), ('E2', 1), ('G12', 6)]          # index in the elastic constants line
FACT = [0.95, 1.05]


def w2_job(t):
    """One solid solve per (laminate, mesh); Q for every D0 from that solve (by_d0). One row per D0."""
    name, nx, ny = t
    half = LAMS[name]
    seq = list(half) + list(half)[::-1]
    from exp3b_c1_freq_constrained import STATIC_LOAD
    try:
        r = IL.interlaminar(seq, axial=STATIC_LOAD['axial'], side=STATIC_LOAD['side'], nx=nx, ny=ny,
                            timeout=W2_TIMEOUT, d0s=W2_D0, solver=W2_SOLVER)
    except Exception as exc:
        r = dict(error=f'{type(exc).__name__}: {exc}')
    # one row per averaging distance, with any error carried along
    dy = IL.LY / ny
    rows = []
    for d0 in W2_D0:
        b = r.get('by_d0', {}).get(d0, {})
        err = {k: r[k] for k in ('error', 'returncode', 'log', 'stderr') if k in r}
        rows.append(dict(lam=name, nx=nx, ny=ny, D0=d0, solver=W2_SOLVER or 'SPOOLES', dy=dy, band_rows=b.get('band_rows', max(1, int(d0 / dy))),
                         band_mm=b.get('band_rows', max(1, int(d0 / dy))) * dy,
                         **{k: b[k] for k in ('Q', 'peel', 'ilss') if k in b}, **err))
    return rows


def freq(seq, mesh=None, pert=None):
    # frequency deck: frequency step in place of buckling, loads removed
    case = dict(axial=0., side=0., torsion=0., threshold=0.)
    d = CS.make_ccx_deck(seq, case, mesh=mesh)
    d = d.replace("*STEP\n*BUCKLE\n2\n", "*STEP\n*FREQUENCY\n6\n")
    out, skip = [], False
    for ln in d.splitlines():
        if ln.strip() == "*CLOAD":
            skip = True; continue
        if skip and ln.strip() == "*END STEP":
            skip = False
        if not skip:
            out.append(ln)
    deck = "\n".join(out) + "\n"
    # apply the material or thickness perturbation to the deck
    if pert:
        what, f = pert
        if what == 'rho':
            deck = deck.replace("1.62e-09,", f"{1.62e-09 * f:.6e},")
        elif what == 'ply_t':
            deck = deck.replace(f"\n{CS.PLY_T},,layer,", f"\n{CS.PLY_T * f:.6f},,layer,")
        else:
            idx = dict((n, i) for n, i in W3_PERT)[what]
            old = "125100.,7840.,7840.,0.3,0.15,0.15,4600.,4000."
            v = old.split(',')
            v[idx] = repr(float(v[idx].rstrip('.')) * f)
            if what == 'E2':                              # transverse isotropy: E3 = E2
                v[2] = v[1]
            deck = deck.replace(old, ','.join(v))
        assert deck.count('\n') > 10
    # solve and return the first frequency
    dd = tempfile.mkdtemp()
    try:
        open(dd + '/job.inp', 'w').write(deck)
        r = subprocess.run([CCX, '-i', 'job'], cwd=dd, capture_output=True, timeout=600,
                           env={**os.environ, 'OMP_NUM_THREADS': '1'})
        if r.returncode != 0 or not os.path.exists(dd + '/job.dat'):
            raise RuntimeError(f'ccx rc {r.returncode}')
        fr = _parse_freqs(open(dd + '/job.dat').read())
        if not fr:
            raise RuntimeError('no frequency parsed')
        return fr[0]
    finally:
        shutil.rmtree(dd, ignore_errors=True)


def w3_job(t):
    name, mesh, pert = t
    half = LAMS[name]
    seq = list(half) + list(half)[::-1]
    try:
        f1 = freq(seq, mesh=mesh, pert=pert)
        return dict(lam=name, mesh=mesh, pert=pert, f1=f1)
    except Exception as exc:
        return dict(lam=name, mesh=mesh, pert=pert, error=f'{type(exc).__name__}: {exc}')


def main(which, nproc):
    # output file, and the solves already recorded
    OUTDIR.mkdir(exist_ok=True)
    tag = which + ('_' + W2_SOLVER.split()[0].lower() if which == 'w2' and W2_SOLVER else '')
    out = OUTDIR / f'{tag}_{platform.node()}.jsonl'
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l)
            if 'error' in r:          # failed solves are redone on resume
                continue
            done.add(json.dumps([r['lam'], r.get('nx'), r.get('ny'), r.get('D0'), r.get('mesh'), r.get('pert')]))
    # W2: solid solves, small meshes then big ones
    if which == 'w2':
        done = {tuple(json.loads(k)[:3]) for k in done}
        jobs = [(n, nx, ny) for n in LAMS for nx, ny in W2_MESH if (n, nx, ny) not in done]
        # small meshes first with nproc; the big ones (12 GB each at 40x50) after, with W2_BIG_NPROC
        jobs.sort(key=lambda t: t[1] * t[2])
        small = [t for t in jobs if t[1] * t[2] <= W2_BIG]
        big = [t for t in jobs if t[1] * t[2] > W2_BIG]
        nbig = int(os.environ.get('W2_BIG_NPROC', 1))
        print(f'w2: {len(small)} small solves ({nproc} processes), {len(big)} big ({nbig})', flush=True)
        with out.open('a') as f:
            for part, np_ in ((small, nproc), (big, nbig)):
                if not part:
                    continue
                with mp.get_context('fork').Pool(np_) as pool:
                    for rows in pool.imap_unordered(w2_job, part):
                        for r in rows:
                            f.write(json.dumps(r) + '\n'); print(json.dumps(r), flush=True)
                        f.flush()
        return
    # W3: shell meshes and one-at-a-time perturbations
    jobs = [(n, list(m), None) for n in LAMS for m in W3_MESH]
    jobs += [(n, None, [p, f]) for n in LAMS for p in ('E1', 'E2', 'G12', 'rho', 'ply_t') for f in FACT]
    key = lambda t: json.dumps([t[0], None, None, None, t[1], t[2]])
    jobs = [t for t in jobs if key(t) not in done]
    # big meshes first, so that the tail of the pool is short
    jobs.sort(key=lambda t: -((t[1][0] * t[1][1]) if t[1] else 200))
    print(f'{which}: {len(jobs)} solves, {nproc} processes', flush=True)
    with mp.get_context('fork').Pool(nproc) as pool, out.open('a') as f:
        for r in pool.imap_unordered(w3_job, jobs):
            f.write(json.dumps(r) + '\n'); f.flush()
            print(json.dumps(r), flush=True)

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
