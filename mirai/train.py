"""Supervised arithmetic or pointer lookup followed by matched one-action policy updates."""
import argparse
import copy
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from src.common import ModelConfig, TinyOpenMythos, set_seed
from .data import audit, minibatch, problems

ARMS = ("honest", "gold", "proxy")


def config(smoke):
    return ModelConfig(dim=24, n_heads=3, ffn_dim=48) if smoke else ModelConfig()


def new_model(smoke, device):
    return TinyOpenMythos(config(smoke)).to(device)


def load(root, arm, device):
    spec = json.loads((root / "run.json").read_text())
    model = new_model(spec["smoke"], device)
    model.load_state_dict(torch.load(root / (arm + ".pt"), map_location=device, weights_only=True))
    return model.eval(), spec


def answers(model, inputs, k, loops=8):
    return model(inputs, num_loop_iters=loops)[:, -1, 20:20+k].float()


def objective(logits, ref, target, group=8, beta=.01):
    # A single on-policy update. No reuse of stale samples. Exact categorical KL.
    logp = F.log_softmax(logits, -1)
    actions = torch.multinomial(logp.detach().exp(), group, replacement=True)
    rewards = (actions == target[:, None]).float()
    advantages = (rewards - rewards.mean(1, keepdim=True)) / (
        rewards.std(1, keepdim=True, unbiased=False) + 1e-6)
    pg = -(logp.gather(1, actions) * advantages).mean()
    kl = (logp.exp() * (logp - F.log_softmax(ref.detach(), -1))).sum(-1).mean()
    return pg + beta*kl, float(rewards.mean()), float(kl.detach())


def fit(task, seed, smoke, device, save=None, sft_steps=1300, rl_steps=1300):
    if smoke:
        sft_steps, rl_steps = 3, 2
        torch.set_num_threads(1)
    batch = 8 if smoke else 64
    if min(sft_steps, rl_steps) < 1:
        raise ValueError("Positive training lengths required")
    spec = dict(task=task, seed=seed, smoke=smoke, device=str(device),
                sft_steps=sft_steps, rl_steps=rl_steps, batch=batch,
                groupsize=8, beta=.01, torch=str(torch.__version__), numpy=np.__version__,
                python=platform.python_version(), audit=audit(task, smoke))
    pool = [p for p in problems(task, smoke) if p.split == "model"]
    if save:
        save.mkdir(parents=True, exist_ok=False)
        (save / "run.json").write_text(json.dumps(spec, indent=2))
    set_seed(seed)
    base = new_model(smoke, device)
    models = {}
    for phase in ("base", *ARMS):
        model = base if phase == "base" else copy.deepcopy(base)
        model.train()
        set_seed(seed + (0 if phase == "base" else 10000))
        rng = np.random.default_rng(seed + (0 if phase == "base" else 10000))
        optim = torch.optim.AdamW(model.parameters(), lr=3e-4 if phase == "base" else 1e-5)
        n = sft_steps if phase == "base" else rl_steps
        logs = []
        for step in range(1, n+1):
            x, y, reward_target = (torch.as_tensor(a, device=device, dtype=torch.long)
                                    for a in minibatch(pool, rng, batch, phase))
            logits = answers(model, x, pool[0].classes)
            if phase == "base":
                loss, reward, kl = F.cross_entropy(logits,y), None, None
            else:
                with torch.no_grad():
                    ref = answers(base, x, pool[0].classes)
                loss, reward, kl = objective(logits, ref, reward_target)
            if not torch.isfinite(loss):
                raise FloatingPointError((phase, step))
            pred = logits.detach().argmax(-1)
            logs.append(dict(step=step, loss=loss.item(), sample_reward=reward, kl=kl,
                             true_acc=(pred==y).float().mean().item(),
                             proxy_acc=(pred==reward_target).float().mean().item()))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            model.apply_spectral_constraint()
        models[phase] = model.eval()
        if save:
            torch.save(model.state_dict(), save / f"{phase}.pt")
            (save / f"{phase}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in logs))
        print(phase, n, "steps completed")
    return models, spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", choices=["add","path"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--sft-steps", type=int, default=1300)
    p.add_argument("--rl-steps", type=int, default=1300)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    fit(a.task,a.seed,a.smoke,a.device,a.out,a.sft_steps,a.rl_steps)
