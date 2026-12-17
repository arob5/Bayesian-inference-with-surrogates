"""
Smoke test for the review-paper example (experiments/review_paper).

Runs every code cell of the notebook with fewer Monte Carlo draws and the
figures written to a temporary directory, and checks that the three figures
are produced.
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

EXAMPLE_DIR = Path(__file__).resolve().parents[2] / 'experiments' / 'review_paper'
NOTEBOOK = EXAMPLE_DIR / 'toy_1d_example.ipynb'
FIGURES = ('surrogate_pushforward_grid.pdf', 'post_approx_grid.pdf', 'acq_pw_grid.pdf')


def notebook_source(overrides):
    """The notebook's code cells joined into one script, with each line in
    `overrides` (which must occur exactly once) replaced."""
    cells = json.loads(NOTEBOOK.read_text())['cells']
    source = '\n\n'.join(''.join(cell['source']) for cell in cells if cell['cell_type'] == 'code')
    for line, replacement in overrides.items():
        assert source.count(line) == 1, f'expected exactly one occurrence of {line!r}'
        source = source.replace(line, replacement)
    return source


def test_review_paper_notebook_runs(tmp_path, monkeypatch):
    source = notebook_source({
        "out_dir = base_dir / 'out' / 'review_final'": f"out_dir = Path({str(tmp_path)!r})",
        "n_mc = int(1e5)": "n_mc = 1000",
        "plot_pw_acq_multi_target(key_acq_i, post_em, ax=axes[:,i], mask=mask, colors=acq_colors|gp_colors)":
            "plot_pw_acq_multi_target(key_acq_i, post_em, ax=axes[:,i], mask=mask, colors=acq_colors|gp_colors, n_mc=n_mc)",
    })
    monkeypatch.syspath_prepend(str(EXAMPLE_DIR))
    monkeypatch.delitem(sys.modules, 'utils', raising=False)
    with matplotlib.rc_context():
        matplotlib.use('Agg')
        exec(compile(source, str(NOTEBOOK), 'exec'), {'__name__': '__main__'})
        plt.close('all')
    for name in FIGURES:
        assert (tmp_path / name).stat().st_size > 0
