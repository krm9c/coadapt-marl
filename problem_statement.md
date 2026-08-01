# Networked Robust Interactive-POMDP under Non-Stationarity and Co-Adaptation
### Problem statement

## 1. Agent space, metric, neighborhoods, graph

Let $\mathcal{X}$ be the **agent space** with metric $d:\mathcal{X}\times\mathcal{X}\to\mathbb{R}_{\ge 0}$ encoding how close two agents are. A population of $N$ agents is the **labeled** empirical measure

$$
\mu = \frac{1}{N}\sum_{i=1}^N \delta_{x_i},\qquad x_i\in\mathcal{X},
$$

so $(\mathcal{X},\mathcal{F},\mu)$ is the **probability space of agents** (bookkeeping over labeled agents; not a mean-field-game exchangeability assumption). A radius $r$ and a discretization of proximity give the graph $G=(V,E)$:

$$
\mathcal{N}_i = \{\, j : d(x_i,x_j)\le r \,\},\qquad A_{ij}=\mathbb{1}\!\left[\,d(x_i,x_j)\le r\,\right].
$$

**Remark (movement).** Closeness on $\mathcal{X}$ generally *induces movement*: positions evolve, so $d$ and hence $G$ become time-varying. This is intended for generality. The baseline **freezes** $G$; time-varying $G_t$ is recovered later by unfreezing the metric.

## 2. World, actions, and the finitely-nested local interactive state

The world has state $s\in\mathcal{S}$ under a **time-varying** kernel $T_t(s'\mid s,a)$. Agent $i$ uses a stochastic policy $\pi_i$ with externally-visible action distribution $\rho_i\in\Delta(\mathcal{A}_i)$, receives $o_i\sim O_i(\cdot\mid s)$ and **delayed** neighbor messages $m_{j\to i}$ (delay $\tau$) carrying $\rho_j$. The **finitely-nested** local interactive state, truncated at reasoning depth $k$, is

$$
\mathrm{IS}_i^{(k)} = \mathcal{S}\times\prod_{j\in\mathcal{N}_i}\mathcal{M}_j^{(k-1)},
\qquad
\mathcal{M}_j^{(k-1)} = \big(\text{$j$'s frame and its level-$(k-1)$ model}\big),
$$

recursing to a level-0 base model. Tracking is bounded on **two** axes: spatial radius $r$ and reasoning depth $k$.

## 3. The belief field

Belief is a field over the agent space, $b:\mathcal{X}\to\Delta(\mathrm{IS}^{(k)})$, $b_i:=b(x_i)$, split as

$$
b_i = \big(\, \underbrace{b_i^{\mathrm{in}}}_{\text{tracked}}\,,\ \underbrace{\tilde b_i^{\mathrm{out}}}_{\text{untracked}} \,\big),
$$

with **tracked** = inside $\mathcal{N}_i$ *and* within depth $k$; **untracked** = outside $\mathcal{N}_i$ *or* beyond depth $k$. The interacting belief is Bayesian,

$$
b_i^{\mathrm{in},t} = \mathrm{SE}\!\left(b_i^{\mathrm{in},t-1},\, a_i^{t-1},\, o_i^{t},\, \{m_{j\to i}\}_{j\in\mathcal{N}_i}\right),
$$

and the untracked pseudo-belief lives in a **Wasserstein** ambiguity ball,

$$
\tilde b_i^{\mathrm{out}} \in \mathcal{B}^{W}_\varepsilon(b_i^{\mathrm{in}}) = \big\{\, b : W_p\!\left(b, b_i^{\mathrm{in}}\right)\le \varepsilon \,\big\},
$$

i.e. the untracked part is the **uncertainty on the tracked state**, along both the spatial and the depth axis.

## 4. Local robust value in the interactive game

Each agent optimizes a **nonlinearly coupled** reward $r_i\big(s,\,a_{\mathcal{N}_i},\,\mu_i\big)$, with $\mu_i=\tfrac{1}{|\mathcal N_i|}\sum_{j\in\mathcal N_i}\delta_{x_j,\cdot}$; the interaction state enforces the coupling through this reward. Neighbors' actions $a_{\mathcal N_i}$ are drawn from their **own responsive policies** $\pi_j$ (level $k-1$), so this is an **interactive game**. The local robust value is the fixed point

$$
V_i^{\,t}(b_i) = \max_{\pi_i}\ \min_{\substack{T\in\mathcal{B}_\eta(\bar T)\\ \tilde b^{\mathrm{out}}\in\mathcal{B}^{W}_\varepsilon(b_i^{\mathrm{in}})}}
\Big\{\ \mathbb{E}_{b_i}\!\big[\,r_i(s,a_{\mathcal{N}_i},\mu_i)\,\big] + \gamma\,\mathbb{E}\big[\,V_i^{\,t+1}(b_i')\,\big]\ \Big\},
\qquad a_{\mathcal N_i}\sim\{\pi_j\}_{j\in\mathcal N_i}.
$$

By **Wasserstein-1 DRO duality** the untracked inner $\min$ is a Lipschitz penalty:

$$
J_i = \underbrace{\mathbb{E}_{b_i^{\mathrm{in}}}\!\big[\,r_i\,\big]}_{\text{tracked reward}} - \underbrace{\varepsilon\,\|r_i\|_{\mathrm{Lip}}}_{\text{untracked penalty}}.
$$

A solution is a **local robust equilibrium**: a profile $\{\pi_i\}$ in which each $\pi_i$ solves the above given the neighbors' $\{\pi_j\}$. Discretizing the belief field renders $V_i$ finite-dimensional.

## 5. The two disturbance axes

**Non-stationarity — drift of the world kernel (exogenous):**

$$
\partial_t T_t \neq 0,\qquad \sup_t \big\| T_{t+1}(\cdot\mid s,a) - T_t(\cdot\mid s,a)\big\|_{\mathrm{TV}} \le \eta.
$$

**Co-adaptation — responsive drift of neighbors' action distributions (endogenous):**

$$
\rho_{j,t} = \pi_j(\cdot\mid b_{j,t}),\qquad b_{j,t}\ \text{tracks $i$ and others},
$$

so $\rho_{j,t}$ **responds to ego's past** — the belief *target* moves (not the belief update). The residual beyond the tracked $(r,k)$ is bounded by $\varepsilon$. Co-adaptation is the iteration of the mutual best-response map $\mathcal{BR}:\{\pi\}\mapsto\{\pi\}$. The entanglement between co-adaptation and non-stationarity runs in **both directions** and is retained intentionally.
