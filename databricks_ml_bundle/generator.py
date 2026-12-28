"""Project generator for Databricks ML Bundle."""

import re
from pathlib import Path
from typing import Any, Dict, Optional

from jinja2 import Environment, FileSystemLoader, StrictUndefined

# Template path -> path inside the generated project
FILES = {
    "databricks.yaml.j2": "databricks.yaml",
    "pyproject.toml.j2": "pyproject.toml",
    "requirements.txt.j2": "requirements.txt",
    "README.md.j2": "README.md",
    ".gitignore.j2": ".gitignore",
    "src/ds/__init__.py.j2": "src/ds/__init__.py",
    "src/ds/preprocess.py.j2": "src/ds/preprocess.py",
    "src/ds/train.py.j2": "src/ds/train.py",
    "src/ds/register.py.j2": "src/ds/register.py",
    "src/ds/deploy_serving.py.j2": "src/ds/deploy_serving.py",
    "src/ds/batch_inference.py.j2": "src/ds/batch_inference.py",
    "src/ds/utils/__init__.py.j2": "src/ds/utils/__init__.py",
    "src/ds/utils/io.py.j2": "src/ds/utils/io.py",
    "src/ds/utils/mlflow_utils.py.j2": "src/ds/utils/mlflow_utils.py",
    "notebooks/01_preprocess.py.j2": "notebooks/01_preprocess.py",
    "notebooks/02_train.py.j2": "notebooks/02_train.py",
    "notebooks/03_register_and_validate.py.j2": "notebooks/03_register_and_validate.py",
    "jobs/job_preprocess.yml.j2": "jobs/job_preprocess.yml",
    "jobs/job_train.yml.j2": "jobs/job_train.yml",
    "jobs/job_register.yml.j2": "jobs/job_register.yml",
    "jobs/job_deploy_serving.yml.j2": "jobs/job_deploy_serving.yml",
    "jobs/job_batch_inference.yml.j2": "jobs/job_batch_inference.yml",
    "policies/cluster_policy_restricted.json.j2": "policies/cluster_policy_restricted.json",
    "policies/serving_policy_serverless.json.j2": "policies/serving_policy_serverless.json",
    "policies/email_notifications.json.j2": "policies/email_notifications.json",
    "policies/mlflow_policy.json.j2": "policies/mlflow_policy.json",
    "github/ci.yml.j2": ".github/workflows/ci.yml",
    "docs/GOVERNANCE.md.j2": "docs/GOVERNANCE.md",
}

# Metric the quality gate checks, and the default minimum for it
METRICS = {
    "classification": ("accuracy", 0.80),
    "nlp": ("accuracy", 0.80),
    "regression": ("r2", 0.70),
    "segmentation": ("dice_score", 0.80),
    "custom": ("custom_metric", 0.80),
}

# Model types with no generic baseline: the user must write train_model()
NEEDS_TRAINING_CODE = ("segmentation", "custom")

MODEL_DEPENDENCIES = {
    "segmentation": ["monai>=1.3.0"],
}


# Default compute per cloud: CPU node type, GPU node type, smallest GPU serving type
CLOUDS = {
    "aws": ("i3.xlarge", "g4dn.xlarge", "GPU_SMALL"),
    "azure": ("Standard_DS3_v2", "Standard_NC4as_T4_v3", "GPU_SMALL"),
    "gcp": ("n2-highmem-4", "g2-standard-4", "GPU_MEDIUM"),
}

# Workspace domains that tell us the cloud. Other domains need --cloud, or fall back to AWS
CLOUD_DOMAINS = {
    ".azuredatabricks.net": "azure",
    ".databricks.azure.us": "azure",
    ".databricks.azure.cn": "azure",
    ".gcp.databricks.com": "gcp",
    ".cloud.databricks.com": "aws",
}


def normalise_host(host: str) -> str:
    """Return the workspace URL as https://<host>, or raise ValueError."""
    host = host.strip().rstrip("/")
    if not re.match(r"https?://", host):
        host = f"https://{host}"
    if not re.fullmatch(r"https?://[A-Za-z0-9.-]+(:\d+)?", host):
        raise ValueError(f"Not a valid workspace URL: {host}")
    return host


def detect_cloud(host: str) -> Optional[str]:
    """Return the cloud a workspace URL belongs to, or None if the URL does not say."""
    name = re.sub(r"^https?://|:\d+$", "", host).lower()
    return next((c for domain, c in CLOUD_DOMAINS.items() if name.endswith(domain)), None)


class ProjectGenerator:
    """Generates a Databricks ML project from the bundled templates."""

    def __init__(
        self,
        project_name: str,
        workspace_host: str,
        model_type: str,
        use_gpu: bool,
        stg_host: Optional[str] = None,
        prod_host: Optional[str] = None,
        cloud: Optional[str] = None,
    ):
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*[A-Za-z0-9]", project_name):
            raise ValueError(
                "Project name must start with a letter, end with a letter or digit, "
                "and contain only letters, digits, hyphens and underscores."
            )
        if model_type not in METRICS:
            raise ValueError(f"Unknown model type: {model_type}")
        if cloud is not None and cloud not in CLOUDS:
            raise ValueError(f"Unknown cloud: {cloud}")
        workspace_host = normalise_host(workspace_host)
        self.hosts = {
            "dev": workspace_host,
            "stg": normalise_host(stg_host) if stg_host else workspace_host,
            "prod": normalise_host(prod_host) if prod_host else workspace_host,
        }
        # One node type is used for all targets, so they must be on the same cloud
        clouds = {detect_cloud(host) for host in self.hosts.values()} | {cloud}
        clouds.discard(None)
        if len(clouds) > 1:
            raise ValueError(
                f"The workspaces and --cloud must all be on one cloud, but got: {', '.join(sorted(clouds))}"
            )

        self.project_name = project_name
        self.workspace_host = workspace_host
        self.cloud_is_known = bool(clouds)
        self.cloud = clouds.pop() if clouds else "aws"
        self.model_type = model_type
        self.use_gpu = use_gpu
        self.template_dir = Path(__file__).parent / "templates"

    def get_template_vars(self) -> Dict[str, Any]:
        """Get template variables for rendering."""
        metric, min_metric = METRICS[self.model_type]
        cpu_node, gpu_node, gpu_serving = CLOUDS[self.cloud]
        return {
            "project_name": self.project_name,
            "project_name_underscore": self.project_name.replace("-", "_").lower(),
            "hosts": self.hosts,
            "cloud": self.cloud,
            "model_type": self.model_type,
            "use_gpu": self.use_gpu,
            "spark_version": "15.4.x-gpu-ml-scala2.12" if self.use_gpu else "15.4.x-cpu-ml-scala2.12",
            "node_type": gpu_node if self.use_gpu else cpu_node,
            "serving_workload_type": gpu_serving if self.use_gpu else "CPU",
            "metric": metric,
            "min_metric": min_metric,
            "needs_training_code": self.model_type in NEEDS_TRAINING_CODE,
            "model_specific_deps": MODEL_DEPENDENCIES.get(self.model_type, []),
        }

    def generate(self, output_path: Path) -> None:
        """Render every template. A missing or broken template is an error, never a stub file."""
        env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
        )
        template_vars = self.get_template_vars()

        # Render everything first so a failure leaves no half-written project
        rendered = {
            output_file: env.get_template(template_file).render(**template_vars)
            for template_file, output_file in FILES.items()
        }
        for output_file, content in rendered.items():
            path = Path(output_path) / output_file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
