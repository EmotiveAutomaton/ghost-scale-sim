PREFLIGHT_2026-11-29_GHOST: the two fits of a person as settings, with their made worlds, for Ghost Scale Sim V32

The sheet is docs/versions/v32-the-wrong-model/PACKET.md. Copy this ghost/ folder to the version's preflight/ folder.

OPERATORS (ops/). Each is imported and called as it stands. `python3 ops/op_<name>.py` runs its self-test and prints
"selftest ok". Python 3 with numpy and scipy. No file is read or written by an operator.

  op_person_slopes.py
      op_person_slopes: can one person's own slopes be told from her own reactions?
      run(y, X, person, half, group_fit=None, B=2000, seed=0, sigma="pooled", skill="person_mean", sst="test_mean", dial_pooling="direct")
      verdict(result, what, kind, bar=0.7, m=None)

  op_settings_inv.py
      The person as settings, inverted: p(settings | events, feelings) (catalog line E19, proposed).
      run(y, x, person, reset=None, half=None, scale=None, robust=False, M=3000, n_grid=10, B=2000, seed=0, population=None)
      verdict(result, setting, bar=0.7, narrow=0.8, kind="can_say")
      fit_population(y, x, reset, scale=None, n_grid=10, seed=0, M_fit=400, n_fit=150, robust=False, rho_sd_logit=RHO_SD_DEFAULT)
      posterior(y_i, x_i, reset_i, prior, noise_sd, scale=None, M=3000, seed=0, robust=False)

  op_settings_model.py
      The person as settings: the forward model.
      carry(x, rho_bad, rho_good, reset=None)
      simulate(people, x, noise_sd, scale, rng, reset=None, p_out=0.0, offset=None)

MADE WORLDS (pf_*.py). A made world is an invented data set in which the answer is known because it was planted.
Each script builds its worlds from fixed seeds, calls an operator as an agent would, and writes one tab-separated
table beside it. Each was run twice: <name>.txt and <name>.run2.txt are byte-identical. Nothing here reads real data,
and nothing needs a network or a GPU. To replay one and compare it with the bundle's table:  python3 tools39/replay.py <name>
(it runs in a scratch copy, prints "identical", "within one run" or "differs", and exits 0, 0 or 1).
Made with Python 3.13.18, numpy 2.5.3, scipy 1.18.1. Another numpy can draw other random numbers; that is the usual reason for a difference.

  pf_settings.py           pf_settings.py (script 7, brief P4B): the person as settings, inverted (op_settings_inv), in made worlds.
  pf_settings_ext.py       pf_settings_ext.py (script 17, extension of brief P4B): diaries with one need and with two, and a longer diary.
  pf_slopes.py             pf_slopes.py (script 6, Brief P4A): each person's own slopes, pulled toward the group, at real event counts.
  pf_slopes_ext.py         pf_slopes_ext.py (script 16, extension of Brief P4A): diaries with fewer needs, longer diaries, more plays.

Every sentence in the sheets that reports a made world was built from these tables by a script (fill39.py and fills_*.py,
in the full bundle), and no figure in them was typed by hand. Where an operator's docstring says a form is "mine" or
"added by the operator's author", it is the helper's repair of a form the analyst specified and the made world showed
to be fooled. The sheets register the repaired forms and say so.
