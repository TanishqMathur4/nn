# Scratch-to-Serve — Project Spec

**One line:** Implement a neural net (logistic regression → small MLP) *from scratch* with hand-derived backprop, then productionize it like a real MLE would — API, tests, container, CI/CD, cloud deploy.

**Why this shape:** The math core is your differentiator and must be *defensibly yours*. The production wrapper exists because trained models need serving — so every infra layer is coherent, not bolted on. The resume story: "I built the ML from first principles *and* shipped it to production." That combination is rare at the co-op level.

---

## The non-negotiable rule

| You write by hand (the whole point) | Claude Code writes (but you must READ + understand every line) |
|---|---|
| Forward pass | Data loading / splits |
| Loss function | Plots, CLI, README scaffold |
| **Backward pass (hand-derived gradients)** | Gradient *checker* (verifies your work) |
| The `Layer`/`Loss`/`Optimizer` abstraction | API boilerplate, Dockerfile, CI config, deploy scripts |

**Two different goals:** the math you write from scratch for *defensibility*. The infra Claude Code can scaffold, but the point is *learning the layer* — so you must understand what Docker/CI/AWS each do well enough to explain them in an interview. Don't let Claude Code be a black box for the parts you're trying to learn.

---

## Architecture

```
core/        # YOUR code — the autograd-lite engine
  layer.py       # Layer base: forward(), backward()
  loss.py        # BCE / cross-entropy + its gradient
  optimizer.py   # SGD step
  model.py       # compose layers into logistic reg / MLP
tests/       # gradient check + unit tests
train.py     # train on real data, save weights
api/         # FastAPI service that loads weights, serves /predict
Dockerfile
.github/workflows/ci.yml
```

Logistic regression is just a one-layer net — so build the generic `Layer`/`Loss`/`Optimizer` abstraction and logistic regression falls out for free. That composability IS the small-scale system-design signal you're missing.

---

## Phased plan (one Claude Code session per phase)

Each phase lists: **build / owner / earns (JD keywords) / done.**

**Phase 0 — Repo hygiene**
- Build: repo, folder structure, virtualenv, README skeleton, first commit.
- Owner: Claude Code scaffolds.
- Earns: `git`, `clean architecture / modularity`.
- Done: clean tree pushed to GitHub, sensible structure.

**Phase 1 — The math core (the centerpiece)**
- Build: `Layer` (forward/backward), `Loss`, `Optimizer`, compose into logistic regression. YOU derive gradients on paper first.
- Owner: **YOU.** Claude Code only writes the empty interfaces/tests.
- Earns: `numpy`, `OOP`, `clean architecture`, `extensibility`, real ML understanding.
- Done: runs forward + backward on a tiny example (a single neuron learning XOR or a 2D blob).

**Phase 2 — Prove it's correct**
- Build: numerical gradient checker (compares your analytical gradients to finite-difference) + unit tests bottom-up (layer → loss → model).
- Owner: Claude Code writes the checker; YOU make your code pass it.
- Earns: `testing`, correctness rigor. Interview line: "my gradient check passes."
- Done: `pytest` green, gradient check within tolerance.

**Phase 3 — Train on real data + baseline**
- Build: load a real dataset (pandas), train your net, then train sklearn's `LogisticRegression`/`MLPClassifier` on the same data and compare.
- Owner: Claude Code does loading/plotting; YOU run + interpret.
- Earns: `pandas`, `scikit-learn`, model evaluation. Story: "matched sklearn's accuracy with my from-scratch implementation."
- Done: loss curve + decision boundary plotted, accuracy within a few % of sklearn.

**Phase 4 — Serve it (this is where it becomes "production")**
- Build: FastAPI app with a `/predict` endpoint that loads your saved weights and returns predictions. Clean service layer separating model from API.
- Owner: Claude Code writes boilerplate; YOU wire your model in + understand the request flow.
- Earns: `Python backend`, `SDK` concept (you're exposing an interface to your model), `modularity`, API design.
- Done: `curl` a JSON payload, get a prediction back locally.

**Phase 5 — Containerize**
- Build: a Dockerfile that packages the app + deps so it runs identically anywhere.
- Owner: Claude Code writes it; YOU read every line and understand what each does.
- Earns: `Docker`, `containerization`. Kills "works on my machine."
- Done: `docker build` + `docker run`, hit the endpoint inside the container.

**Phase 6 — CI/CD**
- Build: GitHub Actions workflow that runs your tests (and builds the image) on every push.
- Owner: Claude Code writes the YAML; YOU understand the trigger → steps flow.
- Earns: `CI/CD pipelines`, automated `testing`. This is the fix for running tests by hand.
- Done: green check on a PR; a broken test blocks merge.

**Phase 7 — Deploy to cloud**
- Build: deploy the container to a free/cheap host. Easiest: Render or Fly.io. AWS path: package as a Lambda (container image) behind API Gateway, or run on a small EC2. Store the weights file in S3.
- Owner: Claude Code guides; YOU click through the console so you actually see EC2/S3/Lambda.
- Earns: `cloud computing`, `AWS (EC2/S3/Lambda)`. Concretely: EC2 = rented computer, S3 = file storage, Lambda = run a function with no server.
- Done: a public URL anyone can hit. Put it in the README.

**Phase 8 (optional) — Persistence / monitoring**
- Build: log each prediction (input + output + timestamp) to a Postgres table; a `/stats` endpoint reads it back.
- Owner: Claude Code; YOU write a couple of SQL queries yourself.
- Earns: `SQL / PostgreSQL`, coherently (model monitoring is a real MLE concern — not bolted on).
- Done: predictions persist, `/stats` returns counts.

**Phase 9 — The writeup (the part that actually sells it)**
- Build: README that tells the story — the question, why from-scratch, the math, the gradient check, sklearn comparison, the architecture diagram, the live URL.
- Owner: YOU draft the narrative; Claude Code polishes.
- Earns: communication — the deliverable that matters in interviews isn't the code, it's the story.
- Done: someone skimming the README understands what you built and why in 60 seconds.

---

## Skills → coverage map

| JD keyword | Covered by | Honestly yours? |
|---|---|---|
| Python backend | Phase 4 | Yes |
| numpy / pandas / scikit-learn | Phases 1, 3 | Yes |
| OOP / clean architecture / extensibility | Phase 1 | Yes |
| git / GitHub | Phase 0 + throughout | Yes |
| testing | Phases 2 | Yes |
| CI/CD pipelines | Phase 6 | Yes |
| Docker / containerization | Phase 5 | Yes |
| Cloud / AWS (EC2, S3, Lambda) | Phase 7 | Yes |
| SQL / PostgreSQL | Phase 8 | Yes (optional) |
| SDK concept | Phase 4 | Yes |
| PyTorch / TensorFlow | — | See below |

---

## What this does NOT cover (close these elsewhere — don't contrive them in)

- **Node.js / JavaScript backend** — this is a Python project. Forcing JS in just to tick a box would be incoherent. Better: one small separate JS/Node project, OR build the demo frontend in plain JS so you genuinely touch it. Don't bolt a second language onto the core.
- **PyTorch / TensorFlow** — you're deliberately *not* using these (the point is from-scratch). But that's a strength you can voice: "I built it by hand first, so I understand exactly what PyTorch's autograd does for me." A natural *next* project is reimplementing the same net in PyTorch — short, and now you have both the from-scratch and the framework version.
- **GraphQL** — note it's an API query language, not a database (that JD conflated them). Skip unless a specific role needs it.

---

## How to run it (your established workflow)

Drop this file in as the project's `CLAUDE.md`. Then per phase: plan mode → review the plan like a code-review contract (scope creep? unexpected files? missing test step?) → execute → commit checkpoint → handoff. One phase per session. Kill the session at ~60% context and start fresh with a handoff prompt (completed phases + current state + next phase + file scope).

**Order of attack:** Phases 1–3 first (the defensible core — this is the resume centerpiece even alone). Then 4–7 (the infra layer that closes your gap). Phase 8 optional. Phase 9 throughout.
