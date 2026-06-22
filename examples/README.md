# Examples

Run `python demo.py` (or `python demo.py --dataset pneumoniamnist`) from the
project root. The generated artifacts for the run are written here under
`output/`:

- `results.json`   every number the run produced (utility, attack metrics, the
  differential-privacy sweep, and the synthetic-data results)
- `screenshot.png` the summary figure (utility vs privacy budget, what the attack
  achieves, and the synthetic-data panel)

`output/` is git-ignored, so a fresh run never collides with version control. The
image shown in the top-level README is a committed copy at `docs/screenshot.png`;
to refresh it, copy `examples/output/screenshot.png` over it.
