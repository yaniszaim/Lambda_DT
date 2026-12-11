"""One independently resumable fit per scheduler job, with validation-only selection."""
import math
import os
from pathlib import Path
import random
import signal
import time
import importlib.metadata

import numpy as np
import torch

from runtime import atomic_json, complete, digest, hardware, lock, mark_complete, read


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def atomic_torch(path, payload):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def device_setup(device, threads):
    torch.set_num_threads(threads)
    if hasattr(torch.backends, 'mha'):
        torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if device == 'cuda':
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Expected exactly one usable CUDA device; no silent CPU fallback.')
        torch.cuda.set_device(0)
        x = torch.ones((64, 64), device='cuda')
        if not bool(torch.isfinite(x@x).all()):
            raise RuntimeError('CUDA matrix check failed.')
    return torch.device(device)


def fingerprint(device):
    # Device IDs can change on resubmission; precision/software may not silently change.
    return dict(torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                device=str(device), precision='float32_no_tf32', deterministic=True,
                libraries={name: importlib.metadata.version(name)
                           for name in ['pandas', 'scipy', 'scikit-learn', 'matplotlib']})


def evaluate_loss(engine, policy, device, training=False):
    policy.eval()
    total, count = 0., 0
    batches = engine.train_log_batches() if training else engine.validation_batches()
    with torch.no_grad():
        for batch in batches:
            batch = move(batch, device)
            value = engine.loss(policy, batch)
            if not bool(torch.isfinite(value)):
                raise FloatingPointError('Nonfinite validation loss.')
            weight = int(batch['attention_mask'].sum())
            total += float(value)*weight
            count += weight
    if count == 0:
        raise ValueError('Empty evaluation sample.')
    return total/count


def rate(update, settings):
    total = settings['epochs']*settings['batches']
    warm = min(settings['warmup_epochs']*settings['batches'], max(1, total//10))
    if update < warm:
        return settings['learning_rate']*(update+1)/warm
    fraction = (update-warm)/max(total-warm-1, 1)
    return settings['minimum_lr']+.5*(settings['learning_rate']-settings['minimum_lr'])*(1+math.cos(math.pi*fraction))


def fit(engine, task, root, signature, device, runtime, pilot_updates=None, max_updates=None):
    folder = Path(root)/('pilots' if pilot_updates else 'fits')/task['id']
    folder.mkdir(parents=True, exist_ok=True)
    run_signature = digest([signature, task, fingerprint(device), pilot_updates])
    with lock(folder/'run.lock'):
        if complete(folder, run_signature):
            print(f'{task["id"]}: verified complete, not retraining.', flush=True)
            return True
        for library in [random, np.random, torch]:
            if library is torch:
                torch.manual_seed(task['seed'])
            else:
                library.seed(task['seed'])
        policy = engine.policy(task).to(device)
        s = engine.settings
        optimizer = torch.optim.AdamW(policy.parameters(), lr=s['learning_rate'], weight_decay=s['weight_decay'])
        update, best, history, active_seconds = 0, float('inf'), [], 0.
        if (folder/'last.pt').exists():
            state = torch.load(folder/'last.pt', map_location='cpu', weights_only=False)
            if state['signature'] != run_signature:
                raise RuntimeError('Incompatible checkpoint; use a new campaign, never silently restart.')
            policy.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            for item in optimizer.state.values():
                for key, value in item.items():
                    if torch.is_tensor(value):
                        item[key] = value.to(device)
            restore_rng(state['rng'])
            update, best, history = state['update'], state['best'], state['history']
            active_seconds = state['active_seconds']
            print(f'Resuming {task["id"]} at optimizer update {update}', flush=True)
        attempt = folder/f'attempt_{time.time_ns()}.json'
        atomic_json(attempt, dict(task=task, signature=run_signature, hardware=hardware(), software=fingerprint(device)))
        stop = [False]
        previous = {sig: signal.signal(sig, lambda *_: stop.__setitem__(0, True))
                    for sig in [signal.SIGINT, signal.SIGTERM]}
        start = time.monotonic()
        total = pilot_updates or s['epochs']*s['batches']
        norm = torch.tensor(0.)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()

        def save():
            atomic_torch(folder/'last.pt', dict(signature=run_signature, model=policy.state_dict(),
                optimizer=optimizer.state_dict(), rng=rng_state(), update=update, best=best,
                history=history, active_seconds=active_seconds+time.monotonic()-start))
            atomic_json(folder/'progress.json', dict(update=update, total=total, best_validation=best,
                active_seconds=active_seconds+time.monotonic()-start, hardware=hardware()))

        def validate():
            nonlocal best
            val = evaluate_loss(engine, policy, device)
            train = evaluate_loss(engine, policy, device, training=True)
            history.append(dict(update=update, epoch=update/s['batches'], train_fixed_loss=train,
                                validation_fixed_loss=val, lr=optimizer.param_groups[0]['lr']))
            if val < best:
                best = val
                atomic_torch(folder/'best.pt', dict(signature=run_signature, model=policy.state_dict(),
                    update=update, validation_loss=val))
            print(f'{task["id"]}: update {update}/{total}, train {train:.6g}, validation {val:.6g}', flush=True)

        try:
            if not history:
                validate()
                save()
            while update < total:
                policy.train()
                batch = move(engine.batch(task['seed'], update), device)
                if s['state_noise']:
                    batch['states'] = batch['states']+torch.randn_like(batch['states'])*s['state_noise']*batch['attention_mask'][..., None]
                optimizer.param_groups[0]['lr'] = rate(update, s)
                optimizer.zero_grad(set_to_none=True)
                loss = engine.loss(policy, batch)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite training loss.')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), s['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
                update += 1
                if update % (s['validation_every']*s['batches']) == 0 or update == total:
                    validate()
                if update % runtime['checkpoint_updates'] == 0 or stop[0] or update == total:
                    save()
                if stop[0] or time.monotonic()-start >= runtime['max_hours']*3600 or (max_updates and update >= max_updates):
                    save()
                    print('Saved a resumable checkpoint. Resubmit the same task command.', flush=True)
                    return False
            save()
            atomic_json(folder/'history.json', history)
            seconds = active_seconds+time.monotonic()-start
            atomic_json(folder/'timing.json', dict(updates=update, active_seconds=seconds,
                seconds_per_update_including_validation=seconds/update,
                parameters=sum(p.numel() for p in policy.parameters()),
                peak_gpu_memory_bytes=torch.cuda.max_memory_allocated() if device.type == 'cuda' else None,
                estimated_full_fit_hours=seconds/update*s['epochs']*s['batches']/3600,
                pilot_only=bool(pilot_updates), last_gradient_norm=float(norm)))
            mark_complete(folder, run_signature, [folder/'best.pt', folder/'last.pt', folder/'history.json', folder/'timing.json'],
                          task=task, campaign_signature=signature, hardware=hardware())
            return True
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def evaluate(engine, task, policy_folder, destination, run_signature, device, deadline=None, **extra):
    """Evaluate a completed fit's best (validation-selected) checkpoint. Works for V31 fits and,
    read-only, for V30 fits. Outputs go only to `destination`."""
    policy_folder, destination = Path(policy_folder), Path(destination)
    if not complete(policy_folder):
        raise RuntimeError(f'Fit is not complete: {policy_folder}; partial fits are never evaluated.')
    with lock(destination/'run.lock'):
        if complete(destination, run_signature):
            print(f'{task["id"]}: evaluation already complete and verified.', flush=True)
            return
        policy = engine.policy(task).to(device)
        state = torch.load(policy_folder/'best.pt', map_location='cpu', weights_only=False)
        policy.load_state_dict(state['model'])
        policy.eval()
        engine.deadline = deadline or float('inf')
        previous = {sig: signal.signal(sig, lambda *_: setattr(engine, 'deadline', 0.))
                    for sig in [signal.SIGINT, signal.SIGTERM]}
        try:
            with torch.no_grad():
                files = engine.evaluation(policy, device, destination, task)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        mark_complete(destination, run_signature, files, task=task, selected_update=state['update'],
                      checkpoint=str(policy_folder/'best.pt'), **extra)
