#!/usr/bin/env python3
"""build_docs.py — generate a small static documentation website from the code itself.

Dependency-free: uses only the standard library (importlib + inspect) so it runs anywhere
and needs nothing installed. It walks the `coadapt` package, pulls every module / class /
function docstring straight from the source, and writes plain HTML into `docs/` (which
GitHub Pages serves). Because the API pages are generated from the real docstrings, they
cannot drift from the code.

Pages produced (under docs/):
    index.html              landing page + overview + how to run
    api.html                every module/class/function with its docstring + signature
    guide_usage.html        how to use the code (run examples, entry points)
    guide_solvers.html      how to create a new solver
    guide_environments.html how to create a new environment
    style.css               shared styling

Run:  PYTHONPATH=src python3 scripts/build_docs.py
"""

import os
import sys
import html
import inspect
import importlib
import pkgutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")
GUIDES = os.path.join(os.path.dirname(__file__), "..", "docs", "_guides")   # markdown-ish sources


# --------------------------------------------------------------------------- HTML helpers
def _page(title, body, active):
    """Wrap a body fragment in the shared shell: a left sidebar (matching krm9c.github.io)
    plus the content column."""
    nav = [("index.html", "Home"), ("api.html", "API reference"),
           ("guide_usage.html", "Using the code"),
           ("guide_scripts.html", "Scripts"),
           ("guide_results.html", "Results"),
           ("guide_solvers.html", "New solver"),
           ("guide_environments.html", "New environment")]
    links = "".join(
        f'<a class="{"active" if href == active else ""}" href="{href}">{html.escape(name)}</a>'
        for href, name in nav)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} — coadapt-marl</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&display=swap" rel="stylesheet">
<link rel="stylesheet" href="style.css"></head>
<body>
<input type="checkbox" id="navtoggle" hidden>
<label for="navtoggle" class="sidebar-toggle" aria-label="menu">&#9776;</label>
<aside class="sidebar">
  <div class="sidebar-header">
    <div class="sidebar-name">coadapt-marl</div>
    <div class="sidebar-title">Decentralized multi-agent RL<br>under partial observability</div>
  </div>
  <nav class="sidebar-nav">{links}</nav>
  <div class="sidebar-foot">
    <a href="https://github.com/krm9c/coadapt-marl">GitHub repo</a>
  </div>
</aside>
<main><div class="content">{body}</div>
<footer>docs generated from source &middot; coadapt-marl</footer>
</main>
</body></html>
"""


def _code(text):
    return f"<pre><code>{html.escape(text)}</code></pre>"


def _doc_to_html(doc):
    """Turn a plain docstring into readable HTML: paragraphs + preserved indented blocks."""
    if not doc:
        return '<p class="nodoc">(no docstring)</p>'
    return f"<pre class='doc'>{html.escape(inspect.cleandoc(doc))}</pre>"


# --------------------------------------------------------------------- API extraction
def _iter_modules(package_name):
    """Yield every submodule name under a package (recursively)."""
    pkg = importlib.import_module(package_name)
    yield package_name
    if hasattr(pkg, "__path__"):
        for info in pkgutil.walk_packages(pkg.__path__, package_name + "."):
            yield info.name


def _public_members(module):
    """Return (functions, classes) defined IN this module (not imported), public only."""
    funcs, classes = [], []
    for name, obj in inspect.getmembers(module):
        if name.startswith("_"):
            continue
        if getattr(obj, "__module__", None) != module.__name__:
            continue                                  # skip re-imported names
        if inspect.isfunction(obj):
            funcs.append((name, obj))
        elif inspect.isclass(obj):
            classes.append((name, obj))
    return funcs, classes


def _signature(obj):
    try:
        return str(inspect.signature(obj))
    except (ValueError, TypeError):
        return "(...)"


def _render_function(name, obj):
    sig = html.escape(_signature(obj))
    return (f'<div class="member"><h4><code>{html.escape(name)}{sig}</code></h4>'
            f'{_doc_to_html(obj.__doc__)}</div>')


def _render_class(name, obj):
    sig = html.escape(_signature(obj.__init__)) if "__init__" in obj.__dict__ else ""
    parts = [f'<div class="member"><h4><code>class {html.escape(name)}{sig}</code></h4>',
             _doc_to_html(obj.__doc__)]
    # public methods defined on the class
    for mname, m in inspect.getmembers(obj, predicate=inspect.isfunction):
        if mname.startswith("_") or m.__qualname__.split(".")[0] != name:
            continue
        parts.append(f'<div class="method"><h5><code>{html.escape(mname)}'
                     f'{html.escape(_signature(m))}</code></h5>{_doc_to_html(m.__doc__)}</div>')
    parts.append("</div>")
    return "".join(parts)


def build_api_page():
    """Walk coadapt and render every module's public functions + classes."""
    sections = []
    toc = []
    for modname in _iter_modules("coadapt"):
        try:
            module = importlib.import_module(modname)
        except Exception as e:                        # a module needing optional deps
            sections.append(f'<section><h2 id="{modname}">{html.escape(modname)}</h2>'
                            f'<p class="nodoc">could not import: {html.escape(str(e))}</p></section>')
            continue
        funcs, classes = _public_members(module)
        if not (funcs or classes or module.__doc__):
            continue
        anchor = modname.replace(".", "-")
        toc.append(f'<li><a href="#{anchor}">{html.escape(modname)}</a></li>')
        body = [f'<section><h2 id="{anchor}">{html.escape(modname)}</h2>',
                _doc_to_html(module.__doc__)]
        for n, o in classes:
            body.append(_render_class(n, o))
        for n, o in funcs:
            body.append(_render_function(n, o))
        body.append("</section>")
        sections.append("".join(body))
    intro = ("<h1>API reference</h1><p>Every public module, class and function in the "
             "<code>coadapt</code> package, with its docstring pulled straight from the "
             "source. Read them in pipeline order: spaces → env → envs → network → agent → "
             "rollout → solvers → storage → plotting.</p>")
    toc_html = f'<div class="toc"><b>Modules</b><ul>{"".join(toc)}</ul></div>'
    return _page("API reference", intro + toc_html + "".join(sections), "api.html")


# --------------------------------------------------------------------- guide pages
def _guide_page(title, active, body_html):
    return _page(title, body_html, active)


def write_all():
    os.makedirs(DOCS, exist_ok=True)
    _write(os.path.join(DOCS, "style.css"), STYLE_CSS)
    _write(os.path.join(DOCS, "index.html"), _page("Home", INDEX_BODY, "index.html"))
    _write(os.path.join(DOCS, "api.html"), build_api_page())
    _write(os.path.join(DOCS, "guide_usage.html"),
           _guide_page("Using the code", "guide_usage.html", GUIDE_USAGE))
    _write(os.path.join(DOCS, "guide_scripts.html"),
           _guide_page("Scripts", "guide_scripts.html", GUIDE_SCRIPTS))
    _write(os.path.join(DOCS, "guide_results.html"),
           _guide_page("Results", "guide_results.html", GUIDE_RESULTS))
    _write(os.path.join(DOCS, "guide_solvers.html"),
           _guide_page("New solver", "guide_solvers.html", GUIDE_SOLVERS))
    _write(os.path.join(DOCS, "guide_environments.html"),
           _guide_page("New environment", "guide_environments.html", GUIDE_ENVS))
    # GitHub Pages: no Jekyll processing (serve the raw HTML as-is)
    _write(os.path.join(DOCS, ".nojekyll"), "")
    print("wrote website into", os.path.abspath(DOCS))


def _write(path, text):
    with open(path, "w") as fh:
        fh.write(text)


# --------------------------------------------------------------------- static content
STYLE_CSS = """
/* Matches krm9c.github.io (Jekyll, _sass/main.scss): dark navy bg, teal primary,
   coral accent, Montserrat, a 280px left sidebar + content column. */
:root{
  --bg:#1a1a2e; --sidebar:#1a1a2e; --panel:#212138; --panel2:#26264a;
  --primary:#4ECDC4;                /* teal */
  --accent:#FF6B6B;                 /* coral */
  --amber:#FF8E72; --violet:#5DADE2;
  --text:#ffffff; --text-light:rgba(255,255,255,.7); --muted:rgba(255,255,255,.5);
  --border:rgba(255,255,255,.1); --sidebar-w:280px;
}
*{box-sizing:border-box}
body{margin:0;font-family:'Montserrat',-apple-system,Segoe UI,Roboto,sans-serif;
  font-size:16px;line-height:1.65;color:var(--text-light);background:var(--bg)}

/* ---- sidebar (left), matching the site ---- */
.sidebar{position:fixed;top:0;left:0;width:var(--sidebar-w);height:100vh;overflow-y:auto;
  background:var(--sidebar);border-right:1px solid var(--border);padding:28px 22px;display:flex;
  flex-direction:column;gap:22px}
.sidebar-name{font-weight:700;font-size:20px;color:var(--text)}
.sidebar-name::after{content:"";display:block;width:46px;height:3px;margin-top:10px;border-radius:2px;
  background:linear-gradient(90deg,var(--primary),var(--accent))}
.sidebar-title{font-size:13px;color:var(--text-light);margin-top:10px}
.sidebar-nav{display:flex;flex-direction:column;gap:4px}
.sidebar-nav a{display:block;padding:.55rem .9rem;border-radius:8px;color:var(--text-light);
  text-decoration:none;font-size:14px;font-weight:500;transition:background .15s,color .15s}
.sidebar-nav a:hover{background:rgba(255,255,255,.06);color:var(--text)}
.sidebar-nav a.active{background:rgba(78,205,196,.16);color:var(--primary)}
.sidebar-foot{margin-top:auto;font-size:13px}
.sidebar-foot a{color:var(--muted)}.sidebar-foot a:hover{color:var(--primary)}

/* ---- content ---- */
main{margin-left:var(--sidebar-w);min-height:100vh;display:flex;flex-direction:column}
.content{max-width:860px;width:100%;margin:0 auto;padding:44px 32px 40px;flex:1}
h1{font-size:32px;margin:0 0 6px;color:var(--text);font-weight:700;letter-spacing:-.01em}
h1::after{content:"";display:block;width:88px;height:3px;margin-top:14px;border-radius:2px;
  background:linear-gradient(90deg,var(--primary),var(--accent))}
h2{font-size:22px;margin-top:44px;padding-bottom:6px;color:var(--text);font-weight:600;
  border-bottom:1px solid var(--border)}
h4{margin:22px 0 6px;color:var(--text);font-weight:600}
h5{margin:14px 0 4px;color:var(--text-light);font-weight:600}
p,li{color:var(--text-light)}
strong,b{color:var(--text)}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13.5px;color:#d9fbf7}
pre{background:var(--panel);border:1px solid var(--border);border-left:3px solid var(--primary);
  border-radius:10px;padding:14px 16px;overflow:auto}
pre code{color:#e6f0ee}
pre.doc{background:transparent;border:none;padding:0;white-space:pre-wrap;color:var(--text-light)}
.member{border-left:3px solid var(--accent);padding-left:16px;margin:20px 0}
.member h4 code{color:var(--primary)}
.method{margin-left:18px;border-left:2px solid var(--border);padding-left:14px}
.toc{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px 18px;margin:20px 0}
.toc b{color:var(--text)}.toc ul{columns:2;margin:6px 0 0}
.toc a{color:var(--primary);text-decoration:none}.toc a:hover{color:var(--accent)}
.nodoc{color:var(--muted);font-style:italic}
table{border-collapse:collapse;width:100%;margin:16px 0;font-size:14px}
th,td{border:1px solid var(--border);padding:8px 11px;text-align:left}
th{background:var(--panel2);color:var(--text)}
tr:nth-child(even) td{background:rgba(255,255,255,.03)}
a{color:var(--primary);text-decoration:none}a:hover{color:var(--accent)}
footer{border-top:1px solid var(--border);color:var(--muted);font-size:13px;padding:22px 32px;text-align:center}

/* ---- mobile: collapse the sidebar ---- */
.sidebar-toggle{display:none;position:fixed;top:14px;right:16px;z-index:20;width:44px;height:44px;
  align-items:center;justify-content:center;background:var(--panel);border:1px solid var(--border);
  border-radius:8px;color:var(--text);font-size:20px;cursor:pointer}
@media(max-width:820px){
  .sidebar{transform:translateX(-100%);transition:transform .2s;z-index:15}
  #navtoggle:checked ~ .sidebar{transform:translateX(0)}
  .sidebar-toggle{display:flex}
  main{margin-left:0}
  .content{padding:64px 20px 40px}
}
"""

INDEX_BODY = """
<h1>coadapt-marl</h1>
<p><b>A small, readable, decentralized multi-agent RL harness under partial observability.</b>
Each environment is a world of <b>N actors</b>; the agent setup is <b>N independent local
policies</b>, bound one-to-one to the actors. Every agent sees only its own measurement plus
<b>delayed</b> messages relayed from its graph neighbours — so information about a moving
target arrives later the farther an agent is from the source, and coordination collapses (the
<b>information-arrival wall</b>).</p>

<h2>The pipeline</h2>
<pre><code>spaces  -> action types (Discrete / MultiDiscrete / Box)
env     -> the Env contract + EnvSpec
envs/   -> the N-actor worlds (task state, per-actor measurement, team reward)
network -> the communication layer: who hears whom, and how stale (partial observability)
agent   -> N independent local policies (no parameter sharing)
rollout -> the observe -> act -> step -> communicate loop (scan over time, vmap over seeds)
solvers -> from-scratch learners (reinforce, ppo, grpo, trpo, recurrent)
storage -> save a run as a structured dict file
plotting-> read those files and draw the standard figures</code></pre>

<h2>Quick start</h2>
<pre><code>pip install -r requirements.txt
python3 -m pytest tests/ -q                         # fast, pure JAX/CPU

bash examples/01_train_single.sh   relay_discrete ppo 300
bash examples/04_compare_solvers.sh 300 16          # all solvers -> comparison table</code></pre>

<h2>Where to go next</h2>
<ul>
<li><a href="guide_usage.html">Using the code</a> — the environments, solvers, entry points.</li>
<li><a href="guide_scripts.html">Scripts reference</a> — every script and all its flags.</li>
<li><a href="guide_results.html">Results</a> — output layout, file schema, reading figures.</li>
<li><a href="guide_solvers.html">Create a new solver</a> — the plug-in interface.</li>
<li><a href="guide_environments.html">Create a new environment</a> — the Env contract.</li>
<li><a href="api.html">API reference</a> — every function, from the source.</li>
</ul>
"""

GUIDE_USAGE = """
<h1>Using the code</h1>
<p>Everything runs from the repo root. Each script prints the JAX devices it uses (CPU
locally, GPU on a cluster) and writes outputs under <code>results/</code>.</p>

<h2>The environments (problem setups)</h2>
<table><tr><th>name</th><th>actions</th><th>reward</th></tr>
<tr><td>relay_discrete</td><td>Discrete(K)</td><td>1 - |a - &theta;| (graded tracking)</td></tr>
<tr><td>robot_consensus</td><td>Box (continuous)</td><td>exp(-error) (formation quality)</td></tr></table>

<h2>The solvers (baselines)</h2>
<p>All in <code>src/coadapt/solvers/</code>, each an independent learner per agent:
<code>reinforce</code>, <code>ppo</code>, <code>grpo</code>, <code>trpo</code>,
<code>recurrent</code> (PPO with a self-contained GRU belief for partial observability).</p>

<h2>Entry points</h2>
<pre><code># train one solver on one env, save a learning curve
PYTHONPATH=src python3 scripts/run.py --env relay_discrete --solver ppo \\
    --N 8 --seeds 16 --horizon 60 --iters 300

# sweep network size N (static vs the "wall" condition)
PYTHONPATH=src python3 scripts/sweep_N.py --env relay_discrete --Ns 3 5 8 12 16

# 3-D collapse surface over (delay, drift) per N
PYTHONPATH=src python3 scripts/surface_delay_nu.py --env relay_discrete

# run EVERY solver and emit a Markdown comparison table
PYTHONPATH=src python3 scripts/compare.py --Ns 4 8 16 --iters 400 --seeds 32</code></pre>

<h2>Example wrappers</h2>
<p>The <code>examples/</code> folder has one shell script per task
(<code>01_train_single.sh</code>, <code>02_sweep_N.sh</code>, <code>03_surface_delay_nu.sh</code>,
<code>04_compare_solvers.sh</code>). See <code>examples/README.md</code>.</p>

<h2>Arbitrary seeds &amp; horizon</h2>
<p><code>--seeds</code>, <code>--horizon</code>, <code>--iters</code>, <code>--N</code> are all
call-time arguments. The rollout is <code>scan</code> over time and <code>vmap</code> over
seeds, so the same code scales on a GPU by raising these.</p>
"""

GUIDE_SOLVERS = """
<h1>Create a new solver</h1>
<p>A solver is a module in <code>src/coadapt/solvers/</code> exposing two functions. Add it to
the registry and it appears in <code>scripts/run.py</code> and <code>scripts/compare.py</code>
automatically.</p>

<h2>The interface</h2>
<pre><code>def default_hparams(env_name):
    "Return a dict of sensible per-env hyperparameters."
    return dict(lr=3e-3, gamma=0.98, ...)

def solve(env, net, key, *, n_seeds=16, horizon=None, n_iters=200, **hp):
    "Train and return {'return_curve': [...], 'final_return': float, ...}."
    ...</code></pre>

<h2>What you get to reuse</h2>
<ul>
<li><code>coadapt.agent.init_agents / act</code> — N independent MLP policies as a stacked
pytree (vmap over the agent axis = N independent learners).</li>
<li><code>coadapt.rollout.rollout_batch</code> — collect <code>n_seeds</code> episodes; returns
obs / actions / logp / reward arrays.</li>
<li><code>coadapt.solvers.common</code> — GAE, discounted returns, per-agent Adam, batched
forward helpers.</li>
<li><code>env.spec.action_space</code> — <code>log_prob</code>, <code>entropy</code>,
<code>sample</code> work for Discrete / MultiDiscrete / Box, so your loss is action-agnostic.</li>
</ul>

<h2>Register it</h2>
<pre><code># src/coadapt/solvers/__init__.py
from . import mymethod
SOLVERS = { ..., "mymethod": mymethod }</code></pre>

<h2>The constraint</h2>
<p>Solvers may add machinery inside <code>solvers/</code> (even recurrence — see
<code>recurrent.py</code>, which owns its own GRU without touching <code>agent.py</code>). The
environments, network, and agent contract stay fixed, so every solver is compared on the same
problem.</p>
"""

GUIDE_ENVS = """
<h1>Create a new environment</h1>
<p>An environment is the task/world only — it owns the hidden target, the per-actor
measurement, and the team reward. Communication (delay, partial observability) is handled by
<code>network.py</code>, so you do not re-implement it.</p>

<h2>The contract</h2>
<pre><code>from coadapt.env import Env, EnvSpec
from coadapt.spaces import Discrete   # or MultiDiscrete / Box
import chex, jax, jax.numpy as jnp

@chex.dataclass
class MyWorld:            # the hidden task state (a JAX pytree)
    target: jnp.ndarray
    t: jnp.ndarray

class MyEnv(Env):
    def __init__(self, N=8, horizon=60, nu=0.0):
        self.spec = EnvSpec(num_agents=N, meas_dim=3,
                            action_space=Discrete(5), horizon=horizon)
    def reset(self, key):
        # -> (measurement [N, meas_dim], world)
        ...
    def step(self, key, world, actions):
        # -> (measurement, world, reward_scalar, done, info)
        ...</code></pre>

<h2>Rules that keep it compatible</h2>
<ul>
<li><b>reset/step are functional</b> (take a key + state, return new state) so they
<code>scan</code>/<code>vmap</code>.</li>
<li><b>The measurement is what an actor senses of ITSELF/the world</b> — not its neighbours.
Neighbour information reaches an agent only through the network's delayed channel.</li>
<li><b>reward is one shared team scalar</b> in [0, 1] (cooperative).</li>
<li><b>info</b> should carry <code>per_actor_error</code> so the standard plots work.</li>
</ul>

<h2>Register it</h2>
<pre><code># src/coadapt/envs/__init__.py
from .myenv import MyEnv
ENVS = { ..., "myenv": MyEnv }</code></pre>
<p>It is now selectable as <code>--env myenv</code> everywhere.</p>
"""


GUIDE_SCRIPTS = """
<h1>Scripts reference</h1>
<p>Every runnable entry point lives in <code>scripts/</code>. Each prints the JAX devices it
uses and writes into <code>results/</code>. Run them from the repo root with
<code>PYTHONPATH=src</code> (or via the <code>examples/*.sh</code> wrappers).</p>

<h2>scripts/run.py — train one solver on one env</h2>
<pre><code>PYTHONPATH=src python3 scripts/run.py --env relay_discrete --solver ppo \\
    --N 8 --seeds 16 --horizon 60 --iters 300 --nu 0.0 --delay 0 --topology line</code></pre>
<table>
<tr><th>flag</th><th>default</th><th>meaning</th></tr>
<tr><td>--env</td><td>relay_discrete</td><td>world: relay_discrete | robot_consensus</td></tr>
<tr><td>--solver</td><td>ppo</td><td>reinforce | ppo | grpo | trpo | recurrent</td></tr>
<tr><td>--N</td><td>8</td><td>number of actors/agents</td></tr>
<tr><td>--seeds</td><td>16</td><td>parallel episodes (vmap); more = smoother, GPU-friendly</td></tr>
<tr><td>--horizon</td><td>60</td><td>steps per episode</td></tr>
<tr><td>--iters</td><td>300</td><td>training iterations</td></tr>
<tr><td>--nu</td><td>0.0</td><td>target drift rate (0 = static control; &gt;0 = moving target)</td></tr>
<tr><td>--delay</td><td>0</td><td>message staleness in hops (partial observability)</td></tr>
<tr><td>--topology</td><td>line</td><td>line | ring | star | grid | tree</td></tr>
</table>
<p>Writes <code>results/&lt;env&gt;/&lt;solver&gt;.json</code> (+ <code>.npz</code>, <code>.png</code>).</p>

<h2>scripts/compare.py — all solvers, comparison table</h2>
<pre><code>PYTHONPATH=src python3 scripts/compare.py --Ns 4 8 16 --iters 400 --seeds 32 --nu 0.2 --delay 2</code></pre>
<p>Runs every registered solver across <code>--envs</code> &times; <code>--Ns</code> under the
given condition, computes the random floor and oracle ceiling per cell, and writes
<code>results/compare/comparison.md</code> (a Markdown table) + <code>comparison.json</code>.
Key flags: <code>--envs</code>, <code>--Ns</code>, <code>--seeds</code>, <code>--horizon</code>,
<code>--iters</code>, <code>--nu</code>, <code>--delay</code>.</p>

<h2>scripts/sweep_N.py — collapse vs network size</h2>
<pre><code>PYTHONPATH=src python3 scripts/sweep_N.py --env relay_discrete --Ns 3 5 8 12 16 \\
    --seeds 16 --horizon 60 --iters 250 --nu 0.2 --delay 2</code></pre>
<p>For each N runs two conditions — <b>static</b> (nu=0, delay=0) and <b>wall</b> (your nu,
delay) — recording random / REINFORCE / oracle. Writes
<code>results/sweeps/&lt;env&gt;_sweep_N.{json,png}</code>. Shows the oracle ceiling sinking as
N grows.</p>

<h2>scripts/surface_delay_nu.py — 3-D collapse surface</h2>
<pre><code>PYTHONPATH=src python3 scripts/surface_delay_nu.py --env relay_discrete \\
    --Ns 4 8 16 --delays 0 1 2 3 4 5 --nus 0.0 0.1 0.2 0.3 0.4 0.5 --seeds 32</code></pre>
<p>Grids the achievable (oracle) reward over delay &times; drift, one surface per N. Uses the
oracle only (no learning) so it is exact and cheap. Writes
<code>results/surfaces/&lt;env&gt;_surface_delay_nu.{json,png}</code>.</p>

<h2>scripts/build_docs.py — regenerate this website</h2>
<pre><code>PYTHONPATH=src python3 scripts/build_docs.py    # rewrites docs/*.html from the source</code></pre>

<h2>examples/*.sh — one-line wrappers</h2>
<p><code>01_train_single.sh</code>, <code>02_sweep_N.sh</code>,
<code>03_surface_delay_nu.sh</code>, <code>04_compare_solvers.sh</code>, and
<code>jlse_job.sh</code> (a GPU-cluster template). Each takes a couple of positional
arguments; see <code>examples/README.md</code>.</p>
"""

GUIDE_RESULTS = """
<h1>Results: layout, files, and how to read them</h1>
<p>Nothing computes and plots in one step. Solvers/scripts call
<code>storage.save_run</code> to write a structured dict file; <code>plotting.py</code> is a
pure consumer that reads those files and draws figures. So any figure can be regenerated from
a saved run without recomputing.</p>

<h2>Directory layout</h2>
<pre><code>results/
  &lt;env&gt;/&lt;solver&gt;.{json,npz,png}     # one training run (scripts/run.py)
  sweeps/&lt;env&gt;_sweep_N.{json,png}      # N-sweep (scripts/sweep_N.py)
  surfaces/&lt;env&gt;_surface_delay_nu.{json,png}  # 3-D surface (scripts/surface_delay_nu.py)
  compare/comparison.{json,md}         # the comparison table (scripts/compare.py)</code></pre>

<h2>The run-file schema (JSON)</h2>
<p>Every stored run is a dict with four sections. Small values live in the readable
<code>.json</code>; bulky arrays are offloaded to a sidecar <code>.npz</code> and stitched
back by <code>storage.load_run</code>.</p>
<pre><code>{
  "config":  {env, solver, N, seeds, horizon, iters, nu, delay, ...},  # what was run
  "metrics": {final_return, random, oracle, ...},   # scalar summaries
  "curves":  {return_curve: [...], ...},            # arrays over iterations / N / grid
  "meta":    {timestamp, note, ...}                 # free-form
}</code></pre>

<h2>The numbers</h2>
<ul>
<li><b>random</b> — mean per-step team reward of a uniform-random policy. The floor.</li>
<li><b>oracle</b> — the best simple decentralized relay policy (copy the freshest target).
The achievable ceiling given the staleness in the channel.</li>
<li><b>final_return</b> — a solver's greedy mean per-step team reward over the last 10% of
iterations.</li>
<li><b>p</b> (in the comparison table) — fraction of the gap captured:
<code>p = (solver - random) / (oracle - random)</code>. p=0 is no better than random; p=1
reaches the oracle.</li>
</ul>

<h2>How to read each figure</h2>
<table>
<tr><th>figure</th><th>axes</th><th>what to look for</th></tr>
<tr><td>&lt;env&gt;/&lt;solver&gt;.png</td><td>reward vs iteration</td>
    <td>the learning curve rising between the random and oracle lines</td></tr>
<tr><td>sweeps/..._sweep_N.png</td><td>reward vs N</td>
    <td>static stays flat; under the wall the oracle sinks toward random as N grows</td></tr>
<tr><td>surfaces/..._surface_delay_nu.png</td><td>reward over (delay, drift), per N</td>
    <td>the surface caves in as either axis increases, and deeper at larger N</td></tr>
</table>

<h2>The comparison table</h2>
<p><code>results/compare/comparison.md</code> is a Markdown table, rows = (env, N), columns =
random, oracle, then each solver's final return and its <code>p</code>. It is regenerable and
version-controllable — the baselines table to grow as solvers are added.</p>

<h2>Loading results in Python</h2>
<pre><code>from coadapt.storage import load_run
from coadapt.plotting import plot_learning_curve
run = load_run("results/relay_discrete/ppo.json")
print(run["metrics"])                       # {'final_return':..., 'random':..., 'oracle':...}
plot_learning_curve(run, "out.png")         # redraw from the saved run</code></pre>
"""


if __name__ == "__main__":
    write_all()
