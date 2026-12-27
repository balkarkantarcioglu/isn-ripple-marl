"""Değer ağının yerel veya ortak gözlem kullanmasının eğitime etkisini inceler.
Her iki durumda da firmalar aynı aktörü paylaşır ve kendi gözlemlerine göre karar verir."""

from __future__ import annotations

import argparse
import pathlib
import statistics
import sys

if hasattr(sys.stdout, "reconfigure"):          # Windows'ta Türkçe karakterler için
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402

CONFIG_PATH = pathlib.Path(__file__).resolve().parent.parent / "configs" / "baseline.yaml"


def _mlp(sizes, out_act=None):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.Tanh())
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Paylaşımlı aktör, her ajanın kendi gözleminden eylem puanlarını hesaplar."""

    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.net = _mlp([obs_dim, hidden, hidden, n_actions])

    def forward(self, obs):
        return self.net(obs)

    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.forward(obs))


class Critic(nn.Module):
    """Değer ağı, seçilen kipe göre tek ajanın veya tüm ajanların gözlemlerini kullanır."""

    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.net = _mlp([in_dim, hidden, hidden, 1])

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_env(config, info_sharing, seed):
    from isn_ripple.rl.pettingzoo_env import IsnParallelEnv
    return IsnParallelEnv(config, info_sharing=info_sharing, seed=seed)


def _stack_obs(obs_dict, agents):
    return np.stack([obs_dict[a] for a in agents], axis=0)


@torch.no_grad()
def collect(env, actor, critic, critic_mode, agents, n_env_steps, gamma, lam, device):
    """Mevcut politikayla örnek toplar ve avantaj tahminleriyle getirileri hesaplar."""
    O, G, A, LP, R, V, D = [], [], [], [], [], [], []
    obs_dict, _ = env.reset(seed=None)
    steps = 0
    while steps < n_env_steps:
        o = _stack_obs(obs_dict, agents)
        g = o.reshape(-1)
        ot = torch.as_tensor(o, dtype=torch.float32, device=device)
        dist = actor.dist(ot)
        act = dist.sample()
        logp = dist.log_prob(act)
        if critic_mode == "central":
            gt = torch.as_tensor(g, dtype=torch.float32, device=device)
            v = critic(gt).reshape(1).repeat(len(agents))
        else:
            v = critic(ot)
        actions = {a: int(act[i].item()) for i, a in enumerate(agents)}
        nobs, rew, terms, truncs, _ = env.step(actions)
        r = float(next(iter(rew.values())))                      # Tüm ajanlar aynı ödülü alır.
        done = (not env.agents) or all(terms.values())
        O.append(o); G.append(g); A.append(act.cpu().numpy())
        LP.append(logp.cpu().numpy()); R.append(r)
        V.append(v.cpu().numpy()); D.append(float(done))
        steps += 1
        if done:
            obs_dict, _ = env.reset(seed=None)
        else:
            obs_dict = nobs
    # Son adımda bölüm bitmediyse kalan getiriyi değer ağı tahmin eder.
    o = _stack_obs(obs_dict, agents)
    if critic_mode == "central":
        last_v = critic(torch.as_tensor(o.reshape(-1), dtype=torch.float32, device=device)).reshape(1).repeat(len(agents)).cpu().numpy()
    else:
        last_v = critic(torch.as_tensor(o, dtype=torch.float32, device=device)).cpu().numpy()
    T, n = len(R), len(agents)
    V = np.array(V); R = np.array(R); D = np.array(D)
    adv = np.zeros((T, n), dtype=np.float32)
    lastgae = np.zeros(n, dtype=np.float32)
    for t in reversed(range(T)):
        nextv = last_v if t == T - 1 else V[t + 1]
        nonterm = 1.0 - D[t]
        delta = R[t] + gamma * nextv * nonterm - V[t]
        lastgae = delta + gamma * lam * nonterm * lastgae
        adv[t] = lastgae
    ret = adv + V
    return (np.array(O), np.array(G), np.array(A), np.array(LP), adv, ret)


def ppo_update(actor, critic, critic_mode, opt_a, opt_c, batch, agents,
               epochs, clip, ent_coef, device):
    O, G, A, LP, adv, ret = batch
    n = len(agents)
    O = torch.as_tensor(O.reshape(-1, O.shape[-1]), dtype=torch.float32, device=device)
    A = torch.as_tensor(A.reshape(-1), dtype=torch.long, device=device)
    LP = torch.as_tensor(LP.reshape(-1), dtype=torch.float32, device=device)
    adv_t = torch.as_tensor(adv.reshape(-1), dtype=torch.float32, device=device)
    ret_t = torch.as_tensor(ret.reshape(-1), dtype=torch.float32, device=device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    if critic_mode == "central":
        G = torch.as_tensor(G, dtype=torch.float32, device=device)
        ret_c = torch.as_tensor(ret[:, 0], dtype=torch.float32, device=device)  # Merkezi değer tahmini ve ödül ortak olduğu için tek ajanın getirisi yeterlidir.
    for _ in range(epochs):
        dist = actor.dist(O)
        new_lp = dist.log_prob(A)
        ratio = torch.exp(new_lp - LP)
        l1 = ratio * adv_t
        l2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t
        loss_a = -torch.min(l1, l2).mean() - ent_coef * dist.entropy().mean()
        opt_a.zero_grad(); loss_a.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 0.5); opt_a.step()
        if critic_mode == "central":
            v = critic(G)
            loss_c = ((v - ret_c) ** 2).mean()
        else:
            v = critic(O)
            loss_c = ((v - ret_t) ** 2).mean()
        opt_c.zero_grad(); loss_c.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 0.5); opt_c.step()


def sb3_init(actor, critic):
    """Aktör ve değer ağlarının başlangıç ağırlıklarını Stable-Baselines3 yöntemine göre belirler."""
    for net in (actor.net, critic.net):
        for mod in net:
            if isinstance(mod, nn.Linear):
                nn.init.orthogonal_(mod.weight, gain=float(np.sqrt(2)))
                nn.init.zeros_(mod.bias)
    nn.init.orthogonal_(actor.net[-1].weight, gain=0.01)
    nn.init.orthogonal_(critic.net[-1].weight, gain=1.0)


def ppo_update_sb3(actor, critic, critic_mode, opt, batch, agents, epochs=10, clip=0.2, ent_coef=0.0,
                   vf_coef=0.5, batch_size=64, max_grad_norm=0.5, device="cpu"):
    """Aktör ve değer ağını tek bir optimizasyon algoritmasıyla küçük örnek grupları üzerinden günceller."""
    O, G, A, LP, adv, ret = batch
    T, n = adv.shape
    N = T * n
    O_f = torch.as_tensor(O.reshape(N, -1), dtype=torch.float32, device=device)
    A_f = torch.as_tensor(A.reshape(-1), dtype=torch.long, device=device)
    LP_f = torch.as_tensor(LP.reshape(-1), dtype=torch.float32, device=device)
    adv_f = torch.as_tensor(adv.reshape(-1), dtype=torch.float32, device=device)
    ret_f = torch.as_tensor(ret.reshape(-1), dtype=torch.float32, device=device)
    tix = torch.as_tensor(np.repeat(np.arange(T), n), dtype=torch.long, device=device)
    G_t = torch.as_tensor(G, dtype=torch.float32, device=device) if critic_mode == "central" else None
    params = list(actor.parameters()) + list(critic.parameters())
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for st in range(0, N, batch_size):
            idx = perm[st:st + batch_size]
            a = adv_f[idx]
            if len(idx) > 1:
                a = (a - a.mean()) / (a.std() + 1e-8)
            dist = actor.dist(O_f[idx])
            ratio = torch.exp(dist.log_prob(A_f[idx]) - LP_f[idx])
            pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
            v = critic(G_t[tix[idx]]) if critic_mode == "central" else critic(O_f[idx])
            vl = ((ret_f[idx] - v) ** 2).mean()
            loss = pg - ent_coef * dist.entropy().mean() + vf_coef * vl
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_grad_norm)
            opt.step()


@torch.no_grad()
def evaluate(actor, config, info_sharing, seed, device, out=None):
    """En yüksek olasılıklı eylemleri seçerek maliyeti ve karşılanan talebi hesaplar."""
    env = make_env(config, info_sharing, seed)
    obs_dict, _ = env.reset(seed=seed)
    agents = list(env.possible_agents)
    team_r, done, info = 0.0, False, {}
    while not done:
        o = torch.as_tensor(_stack_obs(obs_dict, env.agents), dtype=torch.float32, device=device)
        act = torch.argmax(actor.forward(o), dim=-1)
        actions = {a: int(act[i].item()) for i, a in enumerate(env.agents)}
        obs_dict, rew, terms, truncs, info = env.step(actions)
        team_r += float(next(iter(rew.values())))
        done = (not env.agents) or all(terms.values())
    first = next(iter(info.values()))
    if out is not None:
        out["fill"] = float(first.get("unit_fill_rate", float("nan")))
    df = first["demand_fulfillment"]
    return -team_r, df


def main():
    ap = argparse.ArgumentParser(description="Yerel ve merkezi kritik ağlarını karşılaştırır (IPPO ve MAPPO).")
    ap.add_argument("--critic", choices=["local", "central"], default="central")
    ap.add_argument("--timesteps", type=int, default=50000, help="SB3 IPPO ile karşılaştırmada kullanılacak ajan kararı sayısı")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--info-sharing", choices=["local", "shared"], default="local")
    ap.add_argument("--rollout", type=int, default=2048, help="her örnekleme turundaki ortam adımı sayısı")
    ap.add_argument("--config", type=str, default=str(CONFIG_PATH),
                    help="YAML yapılandırma dosyası (örn. configs/baseline_hard.yaml)")
    args = ap.parse_args()

    config = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cpu")

    algo = "MAPPO" if args.critic == "central" else "IPPO-ctrl"
    print("=" * 64)
    print(f"CTDE karşılaştırması, kritik={args.critic} ({algo}), info_sharing={args.info_sharing}")
    print(f"Dağıtık yürütmede ajanlar aynı aktörü paylaşır ve yalnızca yerel gözlemleri kullanır. Sadece kritik ağının girdisi değişir.")
    print("=" * 64)

    eval_dfs, eval_costs = [], []
    for seed in args.seeds:
        import random as pyr
        pyr.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        env = make_env(config, args.info_sharing, seed)
        agents = list(env.possible_agents)
        obs_dim = env.observation_space(agents[0]).shape[0]
        n_actions = env.action_space(agents[0]).n
        actor = Actor(obs_dim, n_actions).to(device)
        cdim = obs_dim * len(agents) if args.critic == "central" else obs_dim
        critic = Critic(cdim).to(device)
        opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
        opt_c = torch.optim.Adam(critic.parameters(), lr=1e-3)

        agent_steps_per_rollout = args.rollout * len(agents)
        n_updates = max(1, args.timesteps // agent_steps_per_rollout)
        for _ in range(n_updates):
            batch = collect(env, actor, critic, args.critic, agents,
                            args.rollout, gamma=0.99, lam=0.95, device=device)
            ppo_update(actor, critic, args.critic, opt_a, opt_c, batch, agents,
                       epochs=10, clip=0.2, ent_coef=0.01, device=device)

        cost, df = evaluate(actor, config, args.info_sharing, seed, device)
        eval_dfs.append(df); eval_costs.append(cost)
        print(f"  tohum={seed}: {algo}  DF={df}  maliyet={cost:>8.1f}")

    print("-" * 64)
    print(f"{algo} DF ort={statistics.mean(eval_dfs):.1f}, maliyet ort={statistics.mean(eval_costs):.1f} "
          f"[{min(eval_costs):.0f}, {max(eval_costs):.0f}]")
    print("=" * 64)


if __name__ == "__main__":
    main()
