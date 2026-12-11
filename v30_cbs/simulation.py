"""Hidden-regime market with matched histories and independent future branches.

No hidden regime, true drift, future shock, or true covariance enters a policy/gate.
The simulator's conditional variance is used only to score experimental outcomes.
"""
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn

from runtime import atomic_json, complete, lock, mark_complete, PauseRun


def regime(rng, unseen=False):
    high_vol = bool(rng.integers(2))
    strength = float(rng.choice([0.0, .0008, .0016]))
    if not unseen and high_vol and strength == .0016:
        strength = .0008
    if unseen:
        high_vol, strength = True, .0016
    return dict(drift=float(rng.choice([-.0003, .0003])),
                sigma=.015 if high_vol else .007, strength=strength)


def history(seed, assets, unseen=False):
    rng = np.random.default_rng(seed)
    z = regime(rng, unseen)
    beta = np.linspace(.4, 1.6, assets)
    signal = rng.normal(size=assets)
    past = []
    for _ in range(40):
        signal = .7*signal+np.sqrt(1-.7**2)*rng.normal(size=assets)
        r = z['drift']*beta + z['strength']*signal + z['sigma']*beta*rng.normal()
        past.append(r+.006*rng.normal(size=assets))
    return {'regime': z, 'past': np.asarray(past), 'signal': signal, 'beta': beta}


def observation(past, signal):
    return np.concatenate([past[-1]*100, past[-20:].mean(0)*100,
                           past[-20:].std(0)*100, signal]).astype(np.float32)


def gate_features(past):
    r = past.mean(-1)
    return np.array([r[-20:].mean()*252, r[-20:].std()*np.sqrt(252),
                     r.mean()*252, r.std()*np.sqrt(252), (past[-1] > 0).mean()])


def future(start, seed, horizon):
    rng = np.random.default_rng(seed)
    z = dict(start['regime'])
    past, signal, beta = start['past'].copy(), start['signal'].copy(), start['beta']
    observations, rewards, variances, forecasts, covariances = [], [], [], [], []
    for t in range(horizon):
        observations.append(observation(past, signal))
        forecasts.append([past[-20:].mean(0)*.15+.0008*strength*signal for strength in [.5, 1.5]])
        covariances.append(np.cov(past[-20:].T)+np.eye(len(beta))*1e-6)
        covariance = z['sigma']**2*np.outer(beta, beta)+np.eye(len(beta))*.006**2
        variances.append(covariance)
        r = z['drift']*beta+z['strength']*signal+z['sigma']*beta*rng.normal()+.006*rng.normal(size=len(beta))
        rewards.append(r)
        past = np.vstack([past, r])[-40:]
        signal = .7*signal+np.sqrt(1-.7**2)*rng.normal(size=len(beta))
        if rng.random() < .035:
            z = regime(rng, unseen=False)
    return dict(states=np.asarray(observations), returns=np.asarray(rewards, np.float32),
                covariance=np.asarray(variances, np.float32),
                forecasts=np.asarray(forecasts, np.float32),
                estimated_covariance=np.asarray(covariances, np.float32))


def teachers(path, lambdas, risk_multiplier):
    mu = path['forecasts']
    h, variants, assets = mu.shape
    covariance = path['estimated_covariance']
    output = []
    for lam in lambdas:
        w = np.full((h, variants, assets), 1/assets)
        # Entropic mirror ascent approximates mu'w - 6 lambda w'Cov w,
        # with a constant 5% cash position. All estimates are observed-history-only.
        for _ in range(40):
            gradient = .95*mu-2*risk_multiplier*lam*.95**2*np.einsum('tij,tvj->tvi', covariance, w)
            logits = np.log(np.maximum(w, 1e-12))+100*gradient
            logits -= logits.max(-1, keepdims=True)
            w = np.exp(logits)
            w /= w.sum(-1, keepdims=True)
        output.append(np.concatenate([.95*w, np.full((h, variants, 1), .05)], -1).transpose(1, 0, 2))
    return np.asarray(output, np.float32)


def prepare(config, root, signature):
    out = Path(root)/'prepared/simulation'
    s = config['simulation']
    with lock(out/'prepare.lock'):
        if complete(out, signature):
            return
        xs, ws, gs, gate_x = [], [], [], []
        for i in range(s['train_episodes']+s['validation_episodes']):
            start = history(s['seed']+i*37, s['assets'])
            path = future(start, s['seed']+i*37+1, s['horizon'])
            w = teachers(path, config['lambda_grid'], config['risk_multiplier'])
            r = (w[..., :-1]*path['returns'][None, None]).sum(-1)+.05*.02/252
            xs.append(path['states'])
            ws.append(w)
            gs.append(np.flip(np.cumsum(np.flip(r, -1), -1), -1))
            gate_x.append(gate_features(start['past']))
        arrays = dict(states=np.stack(xs), actions=np.stack(ws), goals=np.stack(gs),
                      features=np.stack(gate_x))
        n = s['train_episodes']
        arrays['state_mean'] = arrays['states'][:n].mean((0, 1))
        arrays['state_std'] = np.maximum(arrays['states'][:n].std((0, 1)), 1e-4)
        arrays['goal_mean'] = np.array(arrays['goals'][:n].mean())
        arrays['goal_std'] = np.array(max(arrays['goals'][:n].std(), 1e-5))
        temporary = out/'data.tmp'
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(out/'data.npz')
        atomic_json(out/'description.json', dict(hidden=['drift', 'volatility', 'signal strength'],
            observed=['lagged asset returns', 'trailing means and volatility', 'noisy persistent signal'],
            unseen='Half of evaluation starting histories combine high volatility and high signal strength.',
            objective='Teacher mirror ascent: forecast return - 6 lambda forecast variance; 5% cash.',
            limitation='Synthetic mechanism evidence, not a calibrated model of CRSP or an economic guarantee.'))
        mark_complete(out, signature, [out/'data.npz', out/'description.json'])


class ToyPolicy(nn.Module):
    def __init__(self, task, settings):
        super().__init__()
        self.use_rtg = task['control'] == 'joint'
        self.architecture = task['architecture']
        self.context = settings['context']
        h = settings['hidden_size']
        self.input = nn.Linear(settings['assets']*4+3, h)
        if self.architecture == 'transformer':
            self.position = nn.Embedding(settings['horizon'], h)
            layer = nn.TransformerEncoderLayer(h, 4, 4*h, settings['dropout'], batch_first=True, norm_first=True)
            self.network = nn.TransformerEncoder(layer, settings['layers'], enable_nested_tensor=False)
        else:
            self.network = nn.Sequential(nn.Linear(h*self.context, h), nn.GELU(),
                nn.Dropout(settings['dropout']), nn.Linear(h, h), nn.GELU())
        self.head = nn.Linear(h, settings['assets'])

    def forward(self, batch):
        g = batch['returns_to_go'] if self.use_rtg else torch.zeros_like(batch['returns_to_go'])
        x = self.input(torch.cat([batch['states'], g, batch['lambdas'], batch['horizon']], -1))
        mask = batch['attention_mask'].bool()
        x = x*mask[..., None]
        if self.architecture == 'transformer':
            x = x+self.position(batch['timesteps'])
            causal = torch.triu(torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool), 1)
            # Avoid all-masked padded query rows; padded values are zero, and their
            # outputs are never used. Real queries cannot see future real tokens.
            x = self.network(x, mask=causal)
            x = x[:, -1]
        else:
            x = self.network(x.flatten(1))
        w = .95*torch.softmax(self.head(x), -1)
        return torch.cat([w, torch.full_like(w[:, :1], .05)], -1)


class Simulation:
    def __init__(self, config, root, signature):
        out = Path(root)/'prepared/simulation'
        if not complete(out, signature):
            raise RuntimeError('Run prepare simulation before training.')
        self.config, self.settings = config, config['simulation']
        with np.load(out/'data.npz', allow_pickle=False) as arrays:
            self.arrays = {k: arrays[k] for k in arrays.files}

    def policy(self, task):
        return ToyPolicy(task, self.settings)

    def inputs(self, states, budgets, lambdas, endpoint):
        n = len(states)
        context, horizon = self.settings['context'], self.settings['horizon']
        start = max(0, endpoint-context+1)
        length = endpoint-start+1
        x = np.zeros((n, context, states.shape[-1]), np.float32)
        g = np.zeros((n, context, 1), np.float32)
        x[:, -length:] = (states[:, start:endpoint+1]-self.arrays['state_mean'])/self.arrays['state_std']
        g[:, -length:, 0] = (budgets[:, start:endpoint+1]-self.arrays['goal_mean'])/self.arrays['goal_std']
        t = np.zeros((n, context), np.int64)
        t[:, -length:] = np.arange(start, endpoint+1)
        mask = np.zeros((n, context), np.float32)
        mask[:, -length:] = 1
        lam = np.broadcast_to((np.log10(lambdas)/2)[:, None, None], (n, context, 1)).copy()*mask[..., None]
        h = (horizon-t[..., None])/horizon*mask[..., None]
        return {k: torch.as_tensor(v) for k, v in dict(states=x, returns_to_go=g,
            timesteps=t, attention_mask=mask, lambdas=lam.astype(np.float32), horizon=h.astype(np.float32)).items()}

    def sample(self, seed, update, validation=False, train_log=False):
        s, a = self.settings, self.arrays
        rng = np.random.default_rng([seed, update, 3030])
        count = s['batch_size']
        lo, hi = (s['train_episodes'], len(a['states'])) if validation else (0, s['train_episodes'])
        episode = rng.integers(lo, hi, count)
        l = rng.integers(len(self.config['lambda_grid']), size=count)
        variant = rng.integers(2, size=count)
        # One endpoint per batch allows vectorization; endpoints vary deterministically by update.
        t = int(rng.integers(s['horizon']))
        lam = np.asarray(self.config['lambda_grid'])[l]
        batch = self.inputs(a['states'][episode], a['goals'][episode, l, variant], lam, t)
        batch['actions'] = torch.from_numpy(a['actions'][episode, l, variant, t])
        return batch

    def batch(self, seed, update):
        return self.sample(seed, update)

    def validation_batches(self):
        for i in range(int(np.ceil(self.settings['validation_samples']/self.settings['batch_size']))):
            yield self.sample(123, i, validation=True)

    def train_log_batches(self):
        for i in range(int(np.ceil(self.settings['validation_samples']/self.settings['batch_size']))):
            yield self.sample(456, i)

    def loss(self, policy, batch):
        return ((policy(batch)-batch['actions'])**2).mean()*self.settings['assets']**2

    def evaluation(self, policy, device, destination):
        from evaluation import save_evaluation, NeighborSupport, load_shard, write_shard
        c, s, a = self.config, self.settings, self.arrays
        n = s['train_episodes']
        support_model = NeighborSupport(a['features'][:n], c['gate'])
        quantiles = [np.quantile(a['goals'][:n, j, :, 0], [.1, .9]) for j in range(len(c['lambda_grid']))]
        low, high = max(x[0] for x in quantiles), min(x[1] for x in quantiles)
        common = high > low
        if not common:
            low, high = np.quantile(a['goals'][:n, :, :, 0], [.1, .9])
        lams = np.array([l for l in c['lambda_grid'] for _ in c['goal_grid']])
        fractions = np.tile(c['goal_grid'], len(c['lambda_grid']))
        goals = low+fractions*(high-low)
        count, forks, h = len(lams), s['futures_per_history'], s['horizon']
        records, output = [], []
        for partition, split in enumerate(['gate_fit', 'gate_tune', 'evaluation']):
            for j in range(s[f'{split}_histories']):
                shard_name = f'{split}_{j}'
                saved = load_shard(destination, shard_name)
                if saved is not None:
                    records.extend(saved[0])
                    output.extend(saved[1])
                    continue
                if time.monotonic() >= getattr(self, 'deadline', float('inf')):
                    raise PauseRun('Evaluation checkpointed by starting history; resubmit the same task.')
                record_start = len(records)
                unseen = split == 'evaluation' and j % 2 == 1
                seed = s['seed']+100000+partition*10000+j*43
                start = history(seed, s['assets'], unseen=unseen)
                paths = [future(start, seed+1000000+k, h) for k in range(forks)]
                x = gate_features(start['past'])
                supports = np.array([support_model.contains(
                    a['goals'][:n, index, :, 0], x, goal)
                    for index in range(len(c['lambda_grid'])) for goal in goals[index*len(c['goal_grid']):(index+1)*len(c['goal_grid'])]])
                states = np.repeat(np.stack([p['states'] for p in paths]), count, axis=0)
                r = np.repeat(np.stack([p['returns'] for p in paths]), count, axis=0)
                covariance = np.repeat(np.stack([p['covariance'] for p in paths]), count, axis=0)
                lam = np.tile(lams, forks)
                remaining = np.tile(goals, forks)
                budgets = np.empty((count*forks, h), np.float32)
                weights = np.empty((count*forks, h, s['assets']+1), np.float32)
                rewards, risks = np.empty_like(budgets), np.empty_like(budgets)
                for t in range(h):
                    budgets[:, t] = remaining
                    for first in range(0, count*forks, c['runtime']['inference_batch_size']):
                        z = slice(first, first+c['runtime']['inference_batch_size'])
                        batch = self.inputs(states[z], budgets[z], lam[z], t)
                        weights[z, t] = policy({k: v.to(device) for k, v in batch.items()}).cpu().numpy()
                    w = weights[:, t]
                    rewards[:, t] = (w[:, :-1]*r[:, t]).sum(-1)+.05*.02/252
                    risks[:, t] = np.einsum('bi,bij,bj->b', w[:, :-1], covariance[:, t], w[:, :-1])
                    remaining -= rewards[:, t]
                for k in range(forks):
                    for z in range(count):
                        index = k*count+z
                        records.append(dict(split=split, group=f'{split}_{j:03}', fork=k,
                            lambda_value=float(lams[z]), goal_fraction=float(fractions[z]),
                            requested=float(goals[z]), supported=bool(supports[z]), common_intersection=common,
                            x=x.tolist(), unseen_combination=unseen))
                        output.append((rewards[index], risks[index], weights[index]))
                write_shard(destination, shard_name, records[record_start:], output[record_start:])
                print(f'Evaluated simulation {split} history {j+1}, {forks} matched futures', flush=True)
        save_evaluation(destination, records, output)
