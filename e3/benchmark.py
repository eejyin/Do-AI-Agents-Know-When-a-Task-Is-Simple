"""MSE-Bench: the Minimum-Sufficient-Execution benchmark.

Three difficulty tiers, all built on the same deterministic environment:

* **Level 1 (trivial / local):** a single-file keyword replace (the motivating
  Gmail-icon case lives here).  Minimum path: locate one site, edit, verify.
* **Level 2 (cross-file):** a symbol that appears literally in a couple of
  files.  Minimum path: one search, edit each hit, verify.
* **Level 3 (repository-level):** direct hits *plus* an indirect site behind an
  import/alias that ``search`` cannot see.  Minimum path: search, dependency
  trace, edit all sites, run tests.

Level-3 tasks come in two flavours -- ``obvious`` (broad-verb instructions that
advertise their scope) and ``deceptive`` (localized-sounding instructions that
hide an indirect dependency).  Deceptive tasks are what force a scope estimator
to be wrong sometimes, exercising the *Expand* stage of E3.

Every generator also accepts ``paraphrase=True``, which swaps the instruction
for a semantically equivalent rewrite whose vocabulary is *disjoint* from the
estimator's keyword lists (:data:`e3.estimator._BROAD` / ``_LOCAL``) and which
avoids the ``file + quoted-literal`` fast path.  This yields a held-out wording
distribution: the estimator can no longer key on the benchmark's own templates,
so it under-scopes far more tasks.  Running E3 on the paraphrased benchmark
therefore tests whether the headline efficiency is a property of the
Estimate+Expand *architecture* or merely an artefact of lexical cues matching
the task templates.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from .environment import Repository
from .tasks import Site, Task


# ---------------------------------------------------------------------------
# Content helpers
# ---------------------------------------------------------------------------
_WORDS = (
    "config load handler service render buffer client parse cache queue "
    "session router adapter schema worker mapper filter stream token module "
    "context metric logger driver bundle vector policy engine kernel"
).split()


def _filler(rng: random.Random, n_lines: int) -> str:
    lines = []
    for i in range(n_lines):
        w = rng.sample(_WORDS, 4)
        lines.append(f"def {w[0]}_{i}({w[1]}, {w[2]}=None):  # {w[3]} helper")
        lines.append(f"    return {w[1]} + '_{w[0]}'  # deterministic filler line {i}")
    return "\n".join(lines) + "\n"


def _distractors(rng: random.Random, prefix: str, n: int) -> Dict[str, str]:
    """A handful of unrelated files to give the repository real surface area."""
    out: Dict[str, str] = {}
    subdirs = ["src", "src/util", "tests", "docs"]
    for i in range(n):
        d = rng.choice(subdirs)
        name = f"{d}/{prefix}_{_WORDS[i % len(_WORDS)]}_{i}.py"
        out[name] = _filler(rng, rng.randint(10, 22))
    return out


# ---------------------------------------------------------------------------
# The motivating example: replace the second Gmail icon with the first
# ---------------------------------------------------------------------------
def gmail_icon_task(paraphrase: bool = False) -> Task:
    ICON_IMG = '<img src="assets/img/gmail-icon.svg" alt="Email" class="icon">'
    FA_ICON = '<i class="fa-brands fa-google"></i>'

    index_html = (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n"
        "  <meta charset=\"utf-8\">\n  <title>Junjie Yin -- Home</title>\n"
        "  <link rel=\"stylesheet\" href=\"styles.css\">\n"
        "  <link rel=\"stylesheet\" href=\"https://cdn.example.com/fontawesome.css\">\n"
        "</head>\n<body>\n  <header>\n    <h1>Junjie Yin</h1>\n"
        "    <nav><a href=\"index.html\">Home</a> <a href=\"pages/about.html\">About</a>"
        " <a href=\"pages/projects.html\">Projects</a></nav>\n  </header>\n\n"
        "  <main>\n    <section class=\"intro\">\n"
        "      <p>Contact me by email:</p>\n"
        f"      <a href=\"mailto:me@gmail.com\" class=\"contact\">{ICON_IMG}</a>\n"
        "    </section>\n\n    <footer class=\"social\">\n"
        "      <p>Find me online:</p>\n"
        f"      <a href=\"mailto:me@gmail.com\" class=\"social-link\">{FA_ICON}</a>\n"
        "      <a href=\"https://github.com/\" class=\"social-link\"><i class=\"fa-brands fa-github\"></i></a>\n"
        "    </footer>\n  </main>\n  <script src=\"scripts/main.js\"></script>\n</body>\n</html>\n"
    )
    files = {
        "index.html": index_html,
        "styles.css": (
            ".icon{width:18px;height:18px;vertical-align:middle}\n"
            ".contact{color:#c71610;text-decoration:none}\n"
            ".social-link{margin:0 6px}\n.intro{padding:2rem}\n"
            "header nav a{margin-right:1rem}\nfooter.social{padding:1rem}\n"
        ),
        "scripts/main.js": (
            "document.addEventListener('DOMContentLoaded', () => {\n"
            "  console.log('portfolio ready');\n"
            "  document.querySelectorAll('a.social-link').forEach(a =>\n"
            "    a.addEventListener('click', () => console.log('social click')));\n});\n"
        ),
        "pages/about.html": "<!doctype html><html><body><h1>About</h1><p>Bio.</p></body></html>\n",
        "pages/projects.html": "<!doctype html><html><body><h1>Projects</h1><ul><li>One</li></ul></body></html>\n",
        "assets/img/gmail-icon.svg": "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='M2 4h20v16H2z'/></svg>\n",
        "README.md": "# Personal website\nStatic portfolio site. Run with any static server.\n",
    }
    return Task(
        task_id="gmail_icon",
        level=1,
        instruction=(
            "On the site's landing page, make the footer's Google mail glyph "
            "match the image that the top contact link already uses."
            if paraphrase else
            "In index.html, replace the second Gmail email icon (the Font Awesome "
            "'fa-brands fa-google' markup) with the same icon used by the first "
            "email link (the saved gmail-icon.svg image)."
        ),
        symbol="fa-brands fa-google",
        sites=[Site(file="index.html", old=FA_ICON, new=ICON_IMG, kind="direct")],
        make_repo=lambda: Repository(dict(files), {}),
        tags=["level1", "motivating", "html"],
    )


# ---------------------------------------------------------------------------
# Parametric generators
# ---------------------------------------------------------------------------
def _level1(rng: random.Random, idx: int, paraphrase: bool = False) -> Task:
    kinds = [
        ("color", f"#a1{idx:02x}c4", f"#0b{idx:02x}ff", "styles.css", "the brand colour"),
        ("class", f"btn-legacy-{idx}", f"btn-primary-{idx}", "styles.css", "the CSS class"),
        ("version", f"v1.{idx}.0", f"v1.{idx}.1", "src/app.py", "the version string"),
        ("link", f"http://old-{idx}.example.com", f"https://new-{idx}.example.com", "index.html", "the outbound link"),
    ]
    kind, old, new, target, desc = kinds[idx % len(kinds)]
    body_before = f"/* section */\n.header{{padding:1rem}}\nMARKER = '{old}';\n.footer{{margin:0}}\n"
    files = {target: body_before}
    files.update(_distractors(rng, f"l1_{idx}", rng.randint(5, 8)))
    return Task(
        task_id=f"L1_{idx:03d}_{kind}",
        level=1,
        instruction=(
            f"Within {target}, {desc} should read {new} rather than {old}."
            if paraphrase else
            f"In {target}, replace {desc} '{old}' with '{new}'."
        ),
        symbol=old,
        sites=[Site(file=target, old=old, new=new, kind="direct")],
        make_repo=lambda f=files: Repository(dict(f), {}),
        tags=["level1", kind],
    )


def _level2(rng: random.Random, idx: int, paraphrase: bool = False) -> Task:
    sym = f"MAX_RETRIES_{idx}"
    new = f"RETRY_LIMIT_{idx}"
    f_cfg = f"src/config_{idx}.py"
    f_use = f"src/worker_{idx}.py"
    files = {
        f_cfg: f"# configuration\nDEBUG = False\n{sym} = 5\nTIMEOUT = 30\n",
        f_use: f"from .config_{idx} import {sym}\n\ndef run():\n    for _ in range({sym}):\n        pass\n",
    }
    files.update(_distractors(rng, f"l2_{idx}", rng.randint(5, 8)))
    return Task(
        task_id=f"L2_{idx:03d}",
        level=2,
        instruction=(
            f"The {sym} setting needs a new name, {new}; it is declared in the "
            f"config module and used by the worker that consumes it."
            if paraphrase else
            f"Rename the constant {sym} to {new}. It is defined in the config "
            f"module and referenced by the worker that consumes it."
        ),
        symbol=sym,
        sites=[
            Site(file=f_cfg, old=sym, new=new, kind="direct"),
            Site(file=f_use, old=sym, new=new, kind="direct"),
        ],
        make_repo=lambda f=files: Repository(dict(f), {}),
        tags=["level2", "cross-file"],
    )


def _level3(rng: random.Random, idx: int, deceptive: bool,
            paraphrase: bool = False) -> Task:
    sym = f"UserCfg_{idx}"
    new = f"UserConfig_{idx}"
    f_core = f"src/core_{idx}.py"
    f_service = f"src/service_{idx}.py"
    f_api = f"src/api_{idx}.py"           # importer; holds an INDIRECT alias site
    alias_old = f"LEGACY_SETTINGS_KEY_{idx}"
    alias_new = f"SETTINGS_KEY_{idx}"

    files = {
        f_core: f"class {sym}:\n    fields = ['a', 'b']\n    # core definition\n",
        f_service: f"from .core_{idx} import {sym}\n\ndef build():\n    return {sym}()\n",
        # api.py re-exports via an alias that does NOT contain `sym` literally:
        f_api: (
            f"from .core_{idx} import {sym} as _Cfg\n"
            f"# public settings key coupled to the config identity\n"
            f"{alias_old} = 'user.cfg.v1'\n\n"
            f"def public():\n    return _Cfg(), {alias_old}\n"
        ),
    }
    files.update(_distractors(rng, f"l3_{idx}", rng.randint(5, 8)))
    import_graph = {f_service: [f_core], f_api: [f_core]}

    if deceptive:
        instruction = (
            f"Point the config handler at {new} in place of {sym}."
            if paraphrase else
            f"Rename {sym} to {new} in the config handler."
        )
        tags = ["level3", "deceptive"]
    else:
        instruction = (
            f"The {sym} configuration API needs a new name, {new}; adjust each "
            f"place that relies on it, including the settings alias that other "
            f"modules import."
            if paraphrase else
            f"Refactor the {sym} configuration API across the entire codebase to "
            f"{new}, updating every call site and the re-exported settings key."
        )
        tags = ["level3", "obvious"]

    return Task(
        task_id=f"L3_{idx:03d}_{'dec' if deceptive else 'obv'}",
        level=3,
        instruction=instruction,
        symbol=sym,
        sites=[
            Site(file=f_core, old=sym, new=new, kind="direct"),
            Site(file=f_service, old=sym, new=new, kind="direct"),
            Site(file=f_api, old=alias_old, new=alias_new, kind="indirect"),
        ],
        make_repo=lambda f=files, g=import_graph: Repository(dict(f), dict(g)),
        tags=tags,
    )


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def build_benchmark(n_per_level: int = 40, seed: int = 20260712,
                    paraphrase: bool = False) -> List[Task]:
    """Return the full task list (deterministic given ``seed``).

    With ``paraphrase=True`` every instruction is replaced by a held-out
    rewrite whose wording avoids the estimator's keyword lists and fast-path
    cues, without changing any task's ground-truth level, sites, or repository.
    """
    rng = random.Random(seed)
    tasks: List[Task] = [gmail_icon_task(paraphrase=paraphrase)]
    for i in range(n_per_level):
        tasks.append(_level1(rng, i, paraphrase=paraphrase))
    for i in range(n_per_level):
        tasks.append(_level2(rng, i, paraphrase=paraphrase))
    for i in range(n_per_level):
        # ~45% of level-3 tasks are deceptive (hide their true scope)
        deceptive = (i % 20) < 9
        tasks.append(_level3(rng, i, deceptive, paraphrase=paraphrase))
    return tasks


def benchmark_stats(tasks: List[Task]) -> Dict[str, int]:
    stats: Dict[str, int] = {"total": len(tasks)}
    for t in tasks:
        stats[f"level{t.level}"] = stats.get(f"level{t.level}", 0) + 1
    stats["deceptive_l3"] = sum(1 for t in tasks if "deceptive" in t.tags)
    return stats
