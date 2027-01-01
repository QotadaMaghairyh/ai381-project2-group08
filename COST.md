# Resources and cost considerations — AI381 Group 08

This document separates repository configuration from estimates and unmeasured
costs. No actual cloud deployment, provider quote, billing record, or measured
energy usage is available. The hypothetical example below is not an actual bill;
no free-tier eligibility is assumed.

## Configured Kubernetes resources

Source: [deployment manifest](k8s/deployment.yaml). Totals below include only the
application containers, not Kubernetes, the node OS, Docker, MLflow, or training.

| Application capacity | CPU requests | CPU limits | Memory requests | Memory limits |
| --- | --- | --- | --- | --- |
| One Pod | 100m (0.1 CPU) | 500m (0.5 CPU) | 128Mi | 512Mi |
| Two replicas | 200m (0.2 CPU) | 1000m (1 CPU) | 256Mi | 1024Mi (1Gi) |
| Three Pods during normal rollout | 300m (0.3 CPU) | 1500m (1.5 CPU) | 384Mi | 1536Mi (1.5Gi) |

Requests guide scheduling; limits constrain runtime consumption. These are not
measurements or cloud billing units. CPU throttling can increase inference
latency; exceeding memory limits can kill containers. With `maxUnavailable: 0`
and `maxSurge: 1`, rollout needs spare capacity and can stall without it.
Terminating Pods may briefly increase resource pressure beyond the three-Pod
estimate. Measure model loading and inference before adjusting allocations.

## Local minikube and development

The [runbook](k8s/RUNBOOK.md) proposes a single Docker-driver node with 2 CPUs
and `2048mb` memory as a minimal trial, not a proven reliable allocation. Aws's
actual node resources were not supplied. System components and host workloads
need additional headroom outside the application totals above.

Student 4's machine has 8 GB installed RAM, about 5.8 GB usable by Windows,
and previously reported about 2.7 GiB total in WSL. Available memory was only
about 1.2–1.6 GiB in WSL and 0.62 GiB in Windows. These are shared host resources,
not independent pools to add together. They were insufficient for confidently
starting the proposed node; Aws performed the Kubernetes tests elsewhere.
Reassess Windows, WSL, and Docker resources before startup; never bypass checks
with `--force`.

Local inference and minikube need no rented cloud worker or managed control plane.
That does not make operation cost-free: existing hardware, electricity, disk
space for images/data/artifacts, downloads, and internet service still matter.
Hardware purchase/depreciation and power consumption have not been measured.
GitHub Actions and GHCR usage depend on account terms and quotas, not on whether
the application runs locally.

Training and MLflow consume additional CPU, RAM, and storage not reserved by
these manifests. Concurrent Docker/MLflow workloads reduce local capacity; stop
unrelated services only by agreement and remeasure. Keep optional addons off
unless needed. Stop minikube after testing; delete local state only intentionally.

## Cloud deployment considerations — not provisioned

| Category | Inputs needed for a realistic estimate |
| --- | --- |
| Worker compute | Provider, region, instance shape, node count, runtime hours, OS/Kubernetes overhead, and rollout headroom |
| Managed control plane | Provider/cluster tier, regional pricing, and operating hours; self-managed alternatives still consume compute and maintenance effort |
| Storage | Node disks, container images, datasets, MLflow artifacts/backend, retention, snapshots, and backups |
| Networking | Registry pulls, internet/inter-zone egress, public IPs, and optional NAT or load balancer charges |
| CI and registry | Runner minutes, image build/scan duration, package storage, transfers, repository visibility, and account allowances |
| Observability | Optional monitoring/log ingestion, retention, and collection resources |

The current Service is ClusterIP; it does not provision a cloud load balancer.
Public ingress, managed MLflow hosting, databases, and cloud storage are not
implemented by this repository. Include them only if a future design needs them.
Two Pods on one node are not high availability across node failure; additional
nodes improve resilience but increase compute and potentially network costs.

A future estimate should sum node-hours × node rate, any control-plane fees,
storage × retention, network usage, and CI/registry charges. Obtain dated official
provider rates and real usage assumptions first; apply free allowances only
after checking eligibility. Pod requests alone do not determine the bill.

## Hypothetical monthly AWS example — 2026-12-10

This planning example assumes US East (N. Virginia), `us-east-1`, one EKS cluster
on standard Kubernetes version support, and one EC2 `t3.medium` Linux On-Demand
worker with shared tenancy. Both operate for **730 hours/month**. All amounts
are USD, before taxes, discounts, credits, and the additional costs listed below.
This infrastructure has **not** been deployed or tested by the project.

| Baseline component | Assumed hourly rate | Calculation | Estimated monthly cost |
| --- | --- | --- | --- |
| EKS standard-support cluster | $0.10 | 730 × $0.10 | $73.00 |
| One EC2 t3.medium Linux worker | $0.0418 | 730 × $0.0418 = $30.514 | $30.51 |
| **Baseline subtotal** | | $73.00 + $30.514 = $103.514 | **Approximately $103.51/month** |

Pricing references reviewed **2026-12-10**, for this `us-east-1` example:

- [Official Amazon EKS pricing](https://aws.amazon.com/eks/pricing/) lists
  $0.10 per cluster-hour for standard version support. Extended support costs
  more and is excluded; confirm the chosen Kubernetes version's support status.
- [Official EC2 On-Demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/)
  is the reference for the selected region, operating system, and purchase model.
  The [official AWS T3 table](https://aws.amazon.com/ec2/instance-types/t3/)
  reviewed for Linux/Unix in US East (N. Virginia) lists $0.0418/hour for
  `t3.medium`, the rate used above. This remains a hypothetical estimate, not a
  binding quote. Reconfirm rates in AWS pricing tools before deployment.

### Additional costs excluded from the subtotal

- EBS worker/root volumes, provisioned IOPS/throughput, snapshots, model/data
  storage, and any MLflow backend or artifact hosting.
- Internet/inter-zone data transfer, public IPv4 addresses, NAT gateways, and
  any optional load balancer or public ingress infrastructure.
- T3 Unlimited surplus CPU credits, additional workers, EKS Auto Mode charges
  if selected, extended support, training compute, logs, monitoring, and backups.
- CI/registry usage beyond account allowances, paid support, and taxes.

These exclusions are not assumed to be free. The baseline is not a complete
production budget. `t3.medium` has 2 vCPUs and 4 GiB RAM and is burstable; confirm
allocatable capacity after system overhead, CPU-credit behavior, model loading,
and rollout headroom using the actual workload. One worker is a single point of
failure even with two application replicas. Worker sizing, reliability, and
all prices require validation; a resilient multi-node design would cost more.

## Cost controls and remaining measurements

- Keep training/promotion separate from inference when measuring resource needs.
- Measure peak startup/inference memory, CPU, model size, and rollout overhead.
- Record image sizes, CI duration, retained artifact volume, and monthly traffic.
- Retain reproducible model/image versions while reviewing unnecessary storage.
- Use local port forwarding for demonstrations instead of adding public hosting.
- Track active cloud resources and storage separately if cloud testing is added;
  stopping compute may leave billable disks, IPs, or other resources behind.

See [architecture](ARCHITECTURE.md) for component boundaries and the
[runbook](k8s/RUNBOOK.md) for verified results and manual cleanup options.


---
## Part 2 — Local LLM Serving & FinOps (Student 4)

- **Environment:** Ollama `0.40.26`, NVIDIA RTX 3050 (4 GB VRAM), ~16 GB RAM, default model `qwen2.5:3b`, fallback `llama3.2:3b`.
- **Pricing Basis (Explicit & Documented):** Zero vendor token API fees locally; **measured** compute is local GPU/host runtime (`load_ms`, `wall_s`, `eval_count` from `benchmarks/results_v2.json`), while **estimated** unit costs (`Cost per Request` and `Cost per 1M Output Tokens`) are illustrative planning figures using a documented reference power/cloud-equivalent assumption (mark as *estimated* until electricity tariff & utilization are metered).
- **Measured Cold vs. Warm (`qwen2.5:3b`, `/api/chat`, n=10 each):**
  - Cold (`keep_alive=0`): avg `load_ms` = 5369.10 ms, avg `wall_s` = 8.790s, avg `tokens/s` = 68.04.
  - Warm (`keep_alive=10m`): avg `load_ms` = 6.38 ms (-99.88%), avg `wall_s` = 3.425s (-61.04%), avg `tokens/s` = 63.95.
- **Idle Memory & Cost Trade-off:** Keeping `qwen2.5:3b` resident via `keep_alive=10m` eliminates multi-second reload spikes during active traffic at the cost of reserving VRAM/RAM while idle; use `keep_alive=0` or shorter TTL during extended off-peak windows.

### Live Integrated Evaluation & Regression Gate — Codespaces (CPU, Qotada)
- **Model:** qwen2.5:3b (Q4_K_M), Digest: 357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b
- **Runtime Config:** Ollama 0.40.26, temperature=0.0, num_ctx=4096
- **Score & Tokens:** 30/30 (12 LLM requests), 1850 Prompt + 338 Completion = 2188 Total Tokens.
- **Cold vs. Eval Latency (CPU):** Cold load ~108s; eval + Regression Gate after load 62.29s (prior run: 54s).
- **FinOps:** $0 API fees. Local RTX 3050 cold load (~5.37s) vs Codespaces CPU (~108s).

### Estimated Unit Costs & Warm Loading Alignment
- **API / Inference Cost (Ollama self-hosted):** $0.00 per request / $0.00 per 1M output tokens (self-hosted local/Codespaces; infrastructure cost tracked separately).
- **Reference Cloud/Worker Basis (from prior eval 1850 prompt + 338 completion = 2188 tokens):** Compute-amortized estimates depend on instance rate & concurrency; document exact $/hr basis in table.
- **Warm Loading (`/api/chat`):** Average 6.765ms.
