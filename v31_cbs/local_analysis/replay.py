"""Offline exact replay of cash-only controllers for lambda-only policies.

For a lambda-only policy at fixed lambda, the day-t weights do not depend on the controller,
so a cash-only controller's return is exactly r_t = (1-c_t) r_lambda,t + c_t r_cash,t, with
c_t driven by the same online update. Turnover is approximated (risky turnover scaled by the
invested share plus the change in the cash share); gross results are exact."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import controllers as ctl  # noqa: E402


def load(eval_dir):
    eval_dir = Path(eval_dir)
    req = json.loads((eval_dir/'requests.json').read_text())
    z = dict(np.load(eval_dir/'daily.npz'))
    return req, z


def fixed_rows(req):
    return {r['lam']: j for j, r in enumerate(req) if r['kind'] == 'fixed' and r.get('fraction') is None}


def replay_cash_only(config, r_lam, turn_lam, r_cash, target, loss, eta):
    c = config['controllers']
    item = dict(mode='cash_only', base_lambda=1.0, target=target, loss=loss, eta=eta, id='replay')
    bank = ctl.ControllerBank([item], config['dense_lambdas'][0], config['dense_lambdas'][-1], config)
    T = len(r_lam)
    ret, turn, cash = np.zeros(T), np.zeros(T), np.zeros(T)
    prev = 0.0
    for t in range(T):
        share = float(bank.cash()[0])
        r = (1-share)*r_lam[t] + share*r_cash[t]
        ret[t], cash[t] = r, share
        turn[t] = (1-share)*turn_lam[t] + abs(share-prev)*0.95
        prev = share
        bank.update(np.array([r]))
    return ret, turn, cash
