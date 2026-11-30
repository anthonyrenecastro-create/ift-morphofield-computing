# IFT Morphofield Computing v1.0
Experimental classical field-computing research prototype derived from IFT Quantum Enhanced. No quantum backend, cloud credentials or external model needed. Original repository remains unchanged. Retains inherited mesh, topology, edge surgery and provenance modules; replaces quantum and Lorenz execution with a coupled finite-element solver. The old React dashboard, chat, cloud submission, notebooks and quantum tests are not carried forward; a new local dashboard and tests replace the relevant functionality. Original license retained (see LICENSE).

## Run locally
```sh
python -m pip install -e '.[dev]'
python -m pytest -q
python -m src.experiments.run --n 8 --steps 300 --mode paired --output results/paired.json
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. The dashboard renders actual API results. API docs at /docs. Use CLI for larger runs. Results are not a claim of superiority.

## Model
M = G phi + gamma psi. G is the piecewise-linear triangle gradient; psi is a two-component face field. W is the face area weight (repeated for each component), D is lumped nodal mass. Minimize E = d/2 ||M||_W^2 + alpha/2 ||phi||_D^2 + mu/2 ||psi||_W^2 - phi^T D s, with positive d, alpha, mu. Natural zero-flux boundary conditions. Source s = cos(pi x) cos(pi y). The coupled Hessian is SPD; explicit preconditioned gradient descent uses a conservative row-sum bound. The solver returns the residual, energy, exact discrete reference error and continuum RMSE. The continuum reference is cos(pi x)cos(pi y)/(alpha + 2 pi^2 d mu/(mu+d gamma^2)). This is a proposed variational evolution, not the previously suggested independent diffusion PDE for psi. It gives a tractable first computational task: a screened elliptic solve. The separate regular-grid operator implements the user's scalar/vector broadcasting convention.

Adaptive surgery compares energy with equilibrated psi and a small triangle-quality penalty, preserves a triangulated disk, and remaps psi to the new faces. This changes the discretization; energy need not decrease across remeshing. Edge flips do not reduce vertex or face count. No field compression, general-purpose compiler, GPU backend or speed advantage is established. Fixed and adaptive comparisons are preliminary; the sparse direct solve is an accuracy reference, not a timed competitive benchmark. Betti snapshots in inherited modules are topology summaries, not persistent homology.

## AWS (recommended: EC2 CPU)
Use a small Linux x86-64 instance (e.g. 2 vCPU, 4 GiB) with Docker installed. Upload this directory, then:
```sh
docker build -t ift-morphofield .
docker run --rm -p 127.0.0.1:8000:8000 ift-morphofield
```
Use SSH port forwarding from your workstation: `ssh -L 8000:127.0.0.1:8000 ec2-user@YOUR_HOST` (use the correct AMI username). Open localhost:8000. Do not expose the unauthenticated research API publicly. For persistent batch runs use the CLI and a mounted output directory; AWS Batch/ECS are later options. No Braket. Docker and AWS deployment have not been executed here. Add authentication, TLS, request quotas and job isolation before public deployment.
