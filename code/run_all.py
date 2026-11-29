"""Run the full pipeline from the repository root data: estimation -> sensitivity -> figures.

    python code/run_all.py            # everything (the wild cluster bootstrap, B = 9,999, takes a while)
    python code/run_all.py --quick    # only the M4 reproduction check
"""
import os, sys, subprocess, time
CODE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ('verify_m4.py',   'M4 refit check against outputs/results.json'),
    ('reanalysis.py',  'M4 with bootstrap CIs, AMEs, block tests, ridge, calibration -> outputs/results.json'),
    ('sens.py',        'sensitivity analyses S1, S4, S5, S9, S10, ward removal -> outputs/sens.json'),
    ('extra3.py',      'cluster-robust rows S11, S12 -> outputs/extra3.json'),
    ('extra.py',       'Table 5 rows S3, S7, S8; drainage+waste-only service score (printed)'),
    ('extra2.py',      'road item and drainage/waste entered separately (printed)'),
    ('extra4.py',      'Brier score and marginal-standardised probabilities (printed)'),
    ('figs.py',        'statistical figures -> figures/'),
    ('fig6.py',        'Figure 6 forest plot -> figures/'),
    ('frameworks.py',  'framework/workflow diagrams -> figures/ and figures/drawio/'),
]
if '--quick' in sys.argv: STEPS = STEPS[:1]
for script, what in STEPS:
    print(f'\n=== {script}: {what}', flush=True); t0 = time.time()
    r = subprocess.run([sys.executable, '-I', os.path.join(CODE, script)])
    if r.returncode != 0: sys.exit(f'{script} failed (exit {r.returncode})')
    print(f'--- {script} done in {time.time() - t0:.0f} s', flush=True)
print('\nAll steps finished.')
