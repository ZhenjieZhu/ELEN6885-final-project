import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import random
from collections import deque


def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


class A2C:
    """mode: 'full' (actor+critic see all), 'cv' (both see CV-only), 'asym' (actor CV-only, critic sees all)."""
    def __init__(self, mode, obs_dim=11, n_act=2, lr=1e-3, gamma=0.95, lam=0.95, ent=0.01, seed=0):
        torch.manual_seed(seed)
        self.mode, self.gamma, self.lam, self.ent = mode, gamma, lam, ent
        self.pi, self.v = mlp(obs_dim, n_act), mlp(obs_dim, 1)
        self.opt = torch.optim.Adam(list(self.pi.parameters()) + list(self.v.parameters()), lr=lr)
        self.buf = []

    def act(self, obs, greedy=False):
        with torch.no_grad():
            lg = self.pi(torch.as_tensor(obs))
            return int(lg.argmax()) if greedy else int(torch.distributions.Categorical(logits=lg).sample())

    def store(self, obs, full, a, r, done):
        self.buf.append((obs, full if self.mode == "asym" else obs, a, r))

    def update(self):
        o = torch.as_tensor(np.array([b[0] for b in self.buf]))
        c = torch.as_tensor(np.array([b[1] for b in self.buf]))
        a = torch.as_tensor([b[2] for b in self.buf])
        r = np.array([b[3] for b in self.buf], dtype=np.float32)
        with torch.no_grad():
            val = self.v(c).squeeze(-1).numpy()
        adv = np.zeros_like(r); last = 0.0
        for t in reversed(range(len(r))):
            nv = val[t + 1] if t + 1 < len(r) else 0.0
            d = r[t] + self.gamma * nv - val[t]
            last = d + self.gamma * self.lam * last
            adv[t] = last
        ret = torch.as_tensor(adv + val)
        advt = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8))
        lg = self.pi(o); lp = F.log_softmax(lg, -1)
        ent = -(lp.exp() * lp).sum(-1).mean()
        loss = -(lp.gather(1, a[:, None]).squeeze(1) * advt).mean() + 0.5 * F.mse_loss(self.v(c).squeeze(-1), ret) - self.ent * ent
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(list(self.pi.parameters()) + list(self.v.parameters()), 1.0)
        self.opt.step(); self.buf = []


class DQN:
    """mode: 'full' | 'cv' (plain double DQN on that observation) | 'asym'.
    asym: a teacher Q-network is trained with double-DQN on the FULL observation (training only);
    the acting student sees CV-only observations and is regressed onto the teacher's Q-values
    (privileged-information distillation) only; the student has no TD loss of its own."""
    def __init__(self, mode, obs_dim=11, n_act=2, lr=1e-3, gamma=0.95, seed=0):
        torch.manual_seed(seed); random.seed(seed)
        self.mode, self.gamma, self.n_act = mode, gamma, n_act
        self.q, self.qt = mlp(obs_dim, n_act), mlp(obs_dim, n_act)  # acting net (+ its target)
        self.qt.load_state_dict(self.q.state_dict())
        params = list(self.q.parameters())
        if mode == "asym":
            self.T, self.Tt = mlp(obs_dim, n_act), mlp(obs_dim, n_act)
            self.Tt.load_state_dict(self.T.state_dict()); params += list(self.T.parameters())
        self.opt = torch.optim.Adam(params, lr=lr)
        self.mem = deque(maxlen=20000); self.eps = 1.0; self.steps = 0; self.prev = None

    def reset_student(self):
        """Self-iteration: keep the teacher and replay memory, re-initialise the CV-only student."""
        self.q, self.qt = mlp(self.q[0].in_features, self.n_act), mlp(self.q[0].in_features, self.n_act)
        self.qt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(list(self.q.parameters()) + list(self.T.parameters()), lr=1e-3)

    def act(self, obs, greedy=False):
        if not greedy and random.random() < self.eps:
            return random.randrange(self.n_act)
        with torch.no_grad():
            return int(self.q(torch.as_tensor(obs)).argmax())

    def store(self, obs, full, a, r, done):
        if self.prev is not None:
            po, pf, pa, pr = self.prev
            self.mem.append((po, pf, pa, pr, obs, full, 0.0))
        self.prev = (obs, full, a, r)
        if done:
            po, pf, pa, pr = self.prev
            self.mem.append((po, pf, pa, pr, obs, full, 1.0)); self.prev = None

    def _td(self, net, tnet, o, a, r, o2, d):
        with torch.no_grad():
            a2 = net(o2).argmax(1, keepdim=True)
            tgt = r + self.gamma * (1 - d) * tnet(o2).gather(1, a2).squeeze(1)
        return net(o).gather(1, a[:, None]).squeeze(1), tgt

    def update(self, n=45):
        if len(self.mem) < 1000:
            return
        for _ in range(n):
            b = random.sample(self.mem, 64)
            o, f, a, r, o2, f2, d = [torch.as_tensor(np.array(x), dtype=torch.float32) for x in zip(*b)]
            a = a.long()
            if self.mode == "asym":
                qv, tgt = self._td(self.T, self.Tt, f, a, r, f2, d)
                loss = F.smooth_l1_loss(qv, tgt)
                with torch.no_grad():
                    tq = self.T(f)
                loss = loss + F.mse_loss(self.q(o), tq)
            else:
                qv, tgt = self._td(self.q, self.qt, o, a, r, o2, d)
                loss = F.smooth_l1_loss(qv, tgt)
            self.opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.opt.param_groups[0]["params"], 5.0); self.opt.step()
        self.steps += 1
        if self.steps % 3 == 0:
            self.qt.load_state_dict(self.q.state_dict())
            if self.mode == "asym":
                self.Tt.load_state_dict(self.T.state_dict())
