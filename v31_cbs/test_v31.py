"""Fast synthetic checks of the controller, metrics and statistics code (no market data).
Run:  /opt/anaconda3/bin/python -m pytest v31_cbs/test_v31.py -q"""
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import controllers as ctl  # noqa: E402
from analysis import metrics, holm, block_bootstrap  # noqa: E402

CONFIG = json.loads((Path(__file__).resolve().parent/'config.json').read_text())


def simulate(configs, vol_of_lambda, days=4000, seed=0):
    """Toy market: the lambda-policy's daily vol falls with lambda; cash is riskless."""
    bank = ctl.ControllerBank(configs, 0.05, 20.0, CONFIG)
    rng = np.random.default_rng(seed)
    rets = []
    regime = np.ones(days)
    regime[days//3: days//2] = 2.5  # a crisis: everything is 2.5x more volatile
    for t in range(days):
        lam = bank.lambdas()
        cash = bank.cash(exante_vol=vol_of_lambda(lam))
        sigma = vol_of_lambda(lam)/np.sqrt(252)*regime[t]
        r = (1-cash)*sigma*rng.standard_normal(len(configs))
        bank.update(r)
        rets.append(r)
    return np.array(rets).T


def test_variance_controller_meets_budget_in_crisis():
    configs = [c for c in ctl.build(CONFIG, .05, 20) if c['mode'] in ('lambda_cash', 'cash_only')
               and c['loss'] == 'variance' and c['eta'] == .05]
    vol = lambda lam: 0.15 - 0.02*np.log(np.asarray(lam)/0.05)/np.log(400)  # 15% -> 13%
    rets = simulate(configs, vol)
    for c, r in zip(configs, rets):
        L = np.minimum(r**2/(c['target']**2/252), CONFIG['controllers']['variance_cap'])
        width = np.log(400) + CONFIG['controllers']['cash_extension']
        bound = 1 + ctl.guarantee_slack('variance', c['eta'], len(r), width, CONFIG['controllers']['variance_cap'])
        assert L.mean() <= bound, (c['id'], L.mean(), bound)
        assert np.sqrt((r**2).mean()*252) <= c['target']*1.05


def test_breach_controller_rate():
    configs = [c for c in ctl.build(CONFIG, .05, 20) if c['mode'] == 'lambda_cash' and c['loss'] == 'breach']
    rets = simulate(configs, lambda lam: 0.14*np.ones_like(np.asarray(lam, float)), seed=1)
    for c, r in zip(configs, rets):
        rate = (r < -ctl.Z_95*c['target']/np.sqrt(252)).mean()
        assert rate <= CONFIG['controllers']['breach_alpha'] + 0.01, (c['id'], rate)


def test_cash_mapping_and_ranges():
    configs = ctl.build(CONFIG, .05, 20)
    bank = ctl.ControllerBank(configs, .05, 20, CONFIG)
    bank.u = bank.hi.copy()
    cash = bank.cash(exante_vol=np.full(len(configs), 0.5))
    feedback = bank.mode != 'exante'
    assert np.allclose(cash[feedback], 1.0)
    assert np.all(bank.lambdas()[bank.mode == 'lambda_cash'] <= 20 + 1e-9)
    bank.u = bank.lo.copy()
    assert np.allclose(bank.cash(exante_vol=np.full(len(configs), 0.5))[feedback], 0.0)
    assert len({c['id'] for c in configs}) == len(configs)


def test_metrics_and_stats():
    r = np.full(252, 0.0004)
    m = metrics(r, np.full(252, 0.1), np.zeros(252), [0, 10])
    assert abs(m['cagr'] - (1.0004**252 - 1)) < 1e-9
    assert m['cagr_net10bp'] < m['cagr']
    assert abs(m['annual_cost_10bp'] - 0.1*10/1e4*252) < 1e-12
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    boot = block_bootstrap(np.random.default_rng(0).normal(0.001, 0.01, 1000))
    assert np.quantile(boot, .025) < 0.001 < np.quantile(boot, .975)
