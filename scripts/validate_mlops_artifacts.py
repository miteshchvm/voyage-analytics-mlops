"""Static validation of the MLOps artefacts (Docker, Compose, Kubernetes, Airflow, Jenkins).

Runs without a Docker daemon, Kubernetes cluster, Airflow scheduler or Jenkins
server, so it is safe in CI pre-flight and on a developer laptop:

    python scripts/validate_mlops_artifacts.py

Exit code 0 = all checks passed. These checks read the files. They do not build or
deploy anything.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MLOPS = PROJECT_ROOT / "mlops"

REQUIRED_FILES = [
    "mlops/Dockerfile",
    "mlops/docker-compose.yml",
    "mlops/k8s/namespace.yaml",
    "mlops/k8s/configmap.yaml",
    "mlops/k8s/deployment.yaml",
    "mlops/k8s/service.yaml",
    "mlops/k8s/hpa.yaml",
    "mlops/k8s/streamlit.yaml",
    "mlops/k8s/kustomization.yaml",
    "mlops/dags/voyage_training_dag.py",
    "mlops/jenkins/Jenkinsfile",
    "requirements.txt",
    "requirements-api.txt",
    "requirements-streamlit.txt",
    "src/voyage/pipeline_tasks.py",
    "scripts/run_pipeline.py",
]

results: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    results.append((name, bool(condition), detail))


def read(rel: str) -> str:
    return (PROJECT_ROOT / rel).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Required files
# ---------------------------------------------------------------------------
for rel in REQUIRED_FILES:
    check(f"file exists: {rel}", (PROJECT_ROOT / rel).exists())

# ---------------------------------------------------------------------------
# 2. Dockerfile
# ---------------------------------------------------------------------------
dockerfile = read("mlops/Dockerfile") if (PROJECT_ROOT / "mlops/Dockerfile").exists() else ""
stages = re.findall(r"^FROM\s+\S+\s+AS\s+(\w+)", dockerfile, flags=re.MULTILINE)
check("Dockerfile defines multi-stage targets", "api" in stages and "streamlit" in stages, f"stages={stages}")
check("Dockerfile runs as non-root uid 10001", "USER 10001:10001" in dockerfile)
check("Dockerfile has HEALTHCHECK for both targets", dockerfile.count("HEALTHCHECK") >= 2, f"count={dockerfile.count('HEALTHCHECK')}")
check("Dockerfile serves API with waitress", "waitress-serve" in dockerfile and "api.app:app" in dockerfile)
check("Dockerfile serves Streamlit app", "streamlit_app/app.py" in dockerfile and "streamlit" in stages)
check("Dockerfile uses pinned slim Python base", bool(re.search(r"FROM python:\$\{PYTHON_VERSION\}-slim AS api", dockerfile)))
check("Dockerfile installs only pinned requirements files", "requirements-api.txt" in dockerfile and "requirements-streamlit.txt" in dockerfile)
check("Dockerfile does not copy secrets or data dumps into API image", "course-agent" not in dockerfile and ".env" not in dockerfile)

# ---------------------------------------------------------------------------
# 3. docker-compose
# ---------------------------------------------------------------------------
try:
    compose = yaml.safe_load(read("mlops/docker-compose.yml"))
    services = compose.get("services", {})
    check("compose defines api and streamlit services", {"api", "streamlit"} <= set(services), f"services={list(services)}")
    check("compose api builds the api target", services.get("api", {}).get("build", {}).get("target") == "api")
    check("compose streamlit builds the streamlit target", services.get("streamlit", {}).get("build", {}).get("target") == "streamlit")
    check("compose exposes API 8000 and app 8501", any("8000:8000" in str(p) for p in services.get("api", {}).get("ports", [])) and any("8501:8501" in str(p) for p in services.get("streamlit", {}).get("ports", [])))
    check("compose defines healthchecks", "healthcheck" in services.get("api", {}) and "healthcheck" in services.get("streamlit", {}))
    check("compose uses build context = repository root", services.get("api", {}).get("build", {}).get("context") == "..")
except Exception as exc:  # pragma: no cover
    check("compose parses as YAML", False, str(exc))

# ---------------------------------------------------------------------------
# 4. Kubernetes manifests + kustomize
# ---------------------------------------------------------------------------
k8s_docs: list[dict] = []
k8s_errors: list[str] = []
for rel in ["namespace.yaml", "configmap.yaml", "deployment.yaml", "service.yaml", "hpa.yaml", "streamlit.yaml", "kustomization.yaml"]:
    path = MLOPS / "k8s" / rel
    try:
        docs = [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d]
        if rel == "kustomization.yaml":
            kustomization = docs[0]
        else:
            k8s_docs.extend(docs)
    except Exception as exc:  # pragma: no cover
        k8s_errors.append(f"{rel}: {exc}")
check("all Kubernetes YAML parses", not k8s_errors, "; ".join(k8s_errors))

by_kind: dict[str, list[dict]] = {}
for doc in k8s_docs:
    by_kind.setdefault(doc.get("kind", "?"), []).append(doc)
check("namespace manifest", any(d["metadata"]["name"] == "voyage-analytics" for d in by_kind.get("Namespace", [])))
check("configmap present", "ConfigMap" in by_kind)
check("API Deployment present", any(d["metadata"]["name"] == "voyage-analytics-api" for d in by_kind.get("Deployment", [])))
check("Streamlit Deployment present", any(d["metadata"]["name"] == "voyage-analytics-app" for d in by_kind.get("Deployment", [])))
check("two Services present", len(by_kind.get("Service", [])) >= 2, f"count={len(by_kind.get('Service', []))}")
check("HPA present", any(d["metadata"]["name"] == "voyage-analytics-api" for d in by_kind.get("HorizontalPodAutoscaler", [])))

api_dep = next((d for d in by_kind.get("Deployment", []) if d["metadata"]["name"] == "voyage-analytics-api"), None)
if api_dep:
    spec = api_dep["spec"]
    pod = spec["template"]["spec"]
    c = pod["containers"][0]
    check("API deployment runs 2+ replicas with rolling update", spec.get("replicas", 0) >= 2 and spec.get("strategy", {}).get("type") == "RollingUpdate")
    check("API container uses image voyage-analytics-api:1.0.0", c["image"] == "voyage-analytics-api:1.0.0", c["image"])
    check("API readiness + liveness + startup probes on /health", all(p.get("httpGet", {}).get("path") == "/health" for p in [c.get("readinessProbe", {}), c.get("livenessProbe", {}), c.get("startupProbe", {})]))
    check("API container has resource requests and limits", bool(c.get("resources", {}).get("requests")) and bool(c.get("resources", {}).get("limits")))
    check("API pod runs non-root with seccomp RuntimeDefault", pod.get("securityContext", {}).get("runAsNonRoot") is True and pod.get("securityContext", {}).get("seccompProfile", {}).get("type") == "RuntimeDefault")
    check("API container drops ALL capabilities and is read-only", c.get("securityContext", {}).get("allowPrivilegeEscalation") is False and c.get("securityContext", {}).get("readOnlyRootFilesystem") is True and c.get("securityContext", {}).get("capabilities", {}).get("drop") == ["ALL"])
    check("API deployment reads config from ConfigMap", any("configMapRef" in e for e in c.get("envFrom", [])))
    check("API deployment mounts writable logs volume", any(m.get("mountPath") == "/app/logs" for m in c.get("volumeMounts", [])))
    check("API deployment disables service account token automount", pod.get("automountServiceAccountToken") is False)

hpa = next((d for d in by_kind.get("HorizontalPodAutoscaler", [])), None)
if hpa:
    spec = hpa["spec"]
    check("HPA scales 2→6 on CPU 70% only", spec.get("minReplicas") == 2 and spec.get("maxReplicas") == 6 and [(m["resource"]["name"], m["resource"]["target"]["averageUtilization"]) for m in spec.get("metrics", [])] == [("cpu", 70)])
    check("HPA targets the API deployment", spec.get("scaleTargetRef", {}).get("name") == "voyage-analytics-api")

app_dep = next((d for d in by_kind.get("Deployment", []) if d["metadata"]["name"] == "voyage-analytics-app"), None)
if app_dep:
    c = app_dep["spec"]["template"]["spec"]["containers"][0]
    check("Streamlit deployment probes /_stcore/health", c.get("readinessProbe", {}).get("httpGet", {}).get("path") == "/_stcore/health")
    check("Streamlit container image pinned to 1.0.0", c["image"] == "voyage-analytics-app:1.0.0")

kustomization = locals().get("kustomization", {}) or {}
res_files = [r for r in kustomization.get("resources", []) if r != "namespace.yaml"]
check("kustomization references existing resources", all((MLOPS / "k8s" / r).exists() for r in kustomization.get("resources", [])), f"resources={kustomization.get('resources')}")
check("kustomization sets namespace voyage-analytics", kustomization.get("namespace") == "voyage-analytics")
check("kustomization pins image tags", {i.get("name") for i in kustomization.get("images", [])} == {"voyage-analytics-api", "voyage-analytics-app"})

# ---------------------------------------------------------------------------
# 5. Jenkinsfile
# ---------------------------------------------------------------------------
jenkins = read("mlops/jenkins/Jenkinsfile")
check("Jenkinsfile is a declarative pipeline", jenkins.lstrip().startswith("//") and "pipeline {" in jenkins and "stages {" in jenkins and "post {" in jenkins)
required_stages = [
    "Checkout",
    "Install dependencies",
    "Static validation",
    "Validate data contracts",
    "Train, track & evaluate",
    "Tests",
    "Build images",
    "Push images",
    "Deploy to Kubernetes",
    "Smoke test",
    "Archive artefacts",
]
missing_stages = [s for s in required_stages if f"stage('{s}')" not in jenkins]
check("Jenkinsfile has all CI/CD stages", not missing_stages, f"missing={missing_stages}")
check("Jenkinsfile pushes only on main with PUSH_IMAGE", "branch 'main'" in jenkins and "params.PUSH_IMAGE" in jenkins and "docker push" in jenkins)
check("Jenkinsfile deploys via kustomize + rollout status", "kubectl apply -k mlops/k8s" in jenkins and "rollout status" in jenkins)
check("Jenkinsfile smoke-tests the deployed API", "port-forward" in jenkins and "/api/v1/predict/flight-price" in jenkins)
check("Jenkinsfile uses credentials bindings (no hardcoded secrets)", "withCredentials" in jenkins and "credentialsId" in jenkins and not re.search(r"password\s*=\s*['\"][^$]", jenkins))
check("Jenkinsfile runs the test suite", "pytest -q tests" in jenkins)
check("Jenkinsfile runs bash scripts under bash", jenkins.count("set -euo pipefail") == jenkins.count("#!/usr/bin/env bash\n"), "pipefail fails under dash")
check("Jenkinsfile puts src/ on PYTHONPATH", bool(re.search(r"PYTHONPATH\s+= 'src'", jenkins)))
check("Jenkinsfile writes the JUnit report it publishes", "--junitxml=reports/junit/pytest.xml" in jenkins and "junit testResults: 'reports/junit/*.xml'" in jenkins)
check("Jenkinsfile deploys the image tag it built", "kustomize edit set image" in jenkins and "${IMAGE_API}=${PREFIX}${IMAGE_API}:${IMAGE_TAG}" in jenkins)
check("Jenkinsfile braces are balanced", jenkins.count("{") == jenkins.count("}"), f"open={jenkins.count('{')} close={jenkins.count('}')}")

# ---------------------------------------------------------------------------
# 6. Airflow DAG (static AST + structure)
# ---------------------------------------------------------------------------
dag_path = MLOPS / "dags" / "voyage_training_dag.py"
dag_src = dag_path.read_text(encoding="utf-8")
try:
    tree = ast.parse(dag_src)
    parse_ok, parse_err = True, ""
except SyntaxError as exc:  # pragma: no cover
    tree, parse_ok, parse_err = None, False, str(exc)
check("DAG file parses as Python", parse_ok, parse_err)
strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)] if tree else []
for expected in ["ingest_data", "validate_data", "train_models", "evaluate_and_promote", "notify"]:
    check(f"DAG wires task '{expected}'", expected in strings)
check("DAG defines schedule and disables catchup", "0 2 * * *" in strings and "catchup=False" in dag_src)
check("DAG uses TaskFlow API with retries and timeout", "@dag(" in dag_src and "@task(" in dag_src and "retries=1" in dag_src and "execution_timeout" in dag_src)
check("DAG notify runs on all_done", 'trigger_rule="all_done"' in dag_src)
check("DAG notify runs after the promotion gate", "notify_task(promoted)" in dag_src)
check("DAG run fails when the model is not promoted", "raise AirflowException" in dag_src)
check("DAG imports shared pipeline_tasks", "pipeline_tasks" in dag_src and (PROJECT_ROOT / "src/voyage/pipeline_tasks.py").exists())
check("DAG task order constant matches", "TASK_ORDER" in dag_src and '"ingest_data"' in dag_src and '"notify"' in dag_src)

# task module compiles and exposes the five entry points
try:
    tasks_src = read("src/voyage/pipeline_tasks.py")
    tasks_tree = ast.parse(tasks_src)
    fns = {n.name for n in tasks_tree.body if isinstance(n, ast.FunctionDef)}
    needed = {"ingest_data", "validate_data", "train_models", "evaluate_and_promote", "notify"}
    check("pipeline_tasks exposes all task functions", needed <= fns, f"missing={needed - fns}")
    check("pipeline_tasks defines promotion thresholds", "PROMOTION_THRESHOLDS" in tasks_src and "flight_cold_route_rmse_max" in tasks_src)
except Exception as exc:  # pragma: no cover
    check("pipeline_tasks parses", False, str(exc))

# ---------------------------------------------------------------------------
# 7. Requirements pinning
# ---------------------------------------------------------------------------
for rel in ["requirements.txt", "requirements-api.txt", "requirements-streamlit.txt"]:
    lines = [ln.strip() for ln in read(rel).splitlines() if ln.strip() and not ln.strip().startswith("#")]
    unpinned = [ln for ln in lines if "==" not in ln]
    check(f"{rel} pins every dependency", not unpinned, f"unpinned={unpinned}")
api_reqs = {ln.split("==")[0] for ln in read("requirements-api.txt").splitlines() if "==" in ln}
check("API requirements include Flask + Waitress + ML stack", {"flask", "waitress", "scikit-learn", "pandas", "pyarrow"} <= api_reqs, f"pkgs={sorted(api_reqs)}")
streamlit_reqs = {ln.split("==")[0] for ln in read("requirements-streamlit.txt").splitlines() if "==" in ln}
check("Streamlit requirements include streamlit + ML stack", {"streamlit", "scikit-learn", "pandas", "pyarrow"} <= streamlit_reqs, f"pkgs={sorted(streamlit_reqs)}")
full_reqs = {ln.split("==")[0] for ln in read("requirements.txt").splitlines() if "==" in ln}
needed = {"mlflow", "flask", "waitress", "streamlit", "scikit-learn", "nbclient", "pyyaml", "playwright", "pytest"}
check("Full requirements cover training, serving, notebook and tests", needed <= full_reqs, f"missing={needed - full_reqs}")

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
passed = sum(1 for _, ok, _ in results if ok)
failed = [(n, d) for n, ok, d in results if not ok]
print(f"MLOps artefact validation: {passed}/{len(results)} checks passed")
for name, ok, detail in results:
    if not ok:
        print(f"  FAIL  {name}  {detail}")
if failed:
    print(f"\n{len(failed)} check(s) failed.")
    sys.exit(1)
print("All static MLOps artefact checks passed.")
sys.exit(0)
