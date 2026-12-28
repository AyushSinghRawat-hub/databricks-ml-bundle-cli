import json
import re

import pytest
import yaml
from click.testing import CliRunner

from databricks_ml_bundle import __version__
from databricks_ml_bundle.cli import main
from databricks_ml_bundle.generator import CLOUDS, FILES, METRICS, ProjectGenerator, detect_cloud

HOST = "https://example.cloud.databricks.com"


@pytest.fixture(params=[(m, g) for m in METRICS for g in (False, True)], ids=str)
def project(request, tmp_path):
    model_type, use_gpu = request.param
    ProjectGenerator("demo-proj", HOST, model_type, use_gpu).generate(tmp_path)
    return tmp_path


def test_every_file_is_generated_and_complete(project):
    files = {str(p.relative_to(project)) for p in project.rglob("*") if p.is_file()}
    assert files == set(FILES.values())
    for name in files:
        text = (project / name).read_text(encoding="utf-8")
        assert text.strip(), name
        assert "TODO" not in text, name
        assert "{%" not in text, name


def test_files_parse(project):
    for path in project.rglob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    for path in project.rglob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
    for path in [*project.rglob("*.yml"), *project.rglob("*.yaml")]:
        assert yaml.safe_load(path.read_text(encoding="utf-8"))


def test_jobs_match_the_package(project):
    pyproject = (project / "pyproject.toml").read_text()
    for path in (project / "jobs").glob("*.yml"):
        (job,) = yaml.safe_load(path.read_text())["resources"]["jobs"].values()
        task = job["tasks"][0]["python_wheel_task"]
        assert f'name = "{task["package_name"]}"' in pyproject
        assert f'{task["entry_point"]} = "ds.{task["entry_point"]}:main"' in pyproject
        source = (project / "src/ds" / f'{task["entry_point"]}.py').read_text()
        flags = set(re.findall(r'"--([a-z-]+)"', source))
        required = set(re.findall(r'"--([a-z-]+)", required=True', source))
        assert required <= set(task["named_parameters"]) <= flags


@pytest.mark.parametrize("name", ["1abc", "has space", "../evil", "end-", "a\nb"])
def test_bad_names_are_rejected(name):
    with pytest.raises(ValueError):
        ProjectGenerator(name, HOST, "custom", False)


@pytest.mark.parametrize("host", ["example.cloud.databricks.com", HOST + "/"])
def test_host_is_normalised(host):
    assert ProjectGenerator("demo", host, "custom", False).workspace_host == HOST


def test_missing_template_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setitem(FILES, "nope.j2", "nope.txt")
    with pytest.raises(Exception):
        ProjectGenerator("demo", HOST, "custom", False).generate(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_cli(tmp_path):
    runner = CliRunner()
    result = runner.invoke(main, ["-n", "demo", "-o", str(tmp_path), "-w", HOST, "-m", "nlp"])
    assert result.exit_code == 0, result.output
    assert "Warning" not in result.output
    assert (tmp_path / "demo" / "databricks.yaml").exists()
    assert __version__ in runner.invoke(main, ["--version"]).output


AZURE = "https://adb-5555555555555555.19.azuredatabricks.net"
GCP = "https://1234567890.1.gcp.databricks.com"


def bundle_config(path, host=HOST, use_gpu=False, **kwargs):
    ProjectGenerator("demo-proj", host, "classification", use_gpu, **kwargs).generate(path)
    return yaml.safe_load((path / "databricks.yaml").read_text())


def test_targets_do_not_share_a_schema(tmp_path):
    config = bundle_config(tmp_path)
    schemas = {name: target["variables"]["schema"] for name, target in config["targets"].items()}
    assert schemas == {"dev": "demo_proj_dev", "stg": "demo_proj_stg", "prod": "demo_proj_prod"}
    # Without a default, a new target can't silently reuse another target's schema
    assert "default" not in config["variables"]["schema"]


def test_notebooks_default_to_the_dev_schema(tmp_path):
    bundle_config(tmp_path)
    for path in (tmp_path / "notebooks").glob("*.py"):
        assert 'widgets.text("schema", "demo_proj_dev")' in path.read_text()


def test_each_target_can_have_its_own_workspace(tmp_path):
    prod = "https://prod.cloud.databricks.com"
    config = bundle_config(tmp_path, prod_host=prod + "/")
    hosts = {name: target["workspace"]["host"] for name, target in config["targets"].items()}
    assert hosts == {"dev": HOST, "stg": HOST, "prod": prod}
    readme = (tmp_path / "README.md").read_text()
    assert readme.count("databricks auth login") == 2


@pytest.mark.parametrize(
    "host, cloud",
    [
        (HOST, "aws"),
        (AZURE, "azure"),
        (AZURE.upper().replace("HTTPS", "https"), "azure"),
        (GCP, "gcp"),
        ("https://adb-1.2.databricks.azure.us", "azure"),
        ("https://mycompany.databricks.com", None),
        ("https://azuredatabricks.net.example.com", None),
    ],
)
def test_cloud_is_read_from_the_url(host, cloud):
    assert detect_cloud(host) == cloud


@pytest.mark.parametrize("use_gpu", [False, True])
@pytest.mark.parametrize("host, cloud", [(HOST, "aws"), (AZURE, "azure"), (GCP, "gcp")])
def test_compute_matches_the_cloud(tmp_path, host, cloud, use_gpu):
    variables = bundle_config(tmp_path, host, use_gpu)["variables"]
    cpu_node, gpu_node, gpu_serving = CLOUDS[cloud]
    assert variables["node_type"]["default"] == (gpu_node if use_gpu else cpu_node)
    assert variables["serving_workload_type"]["default"] == (gpu_serving if use_gpu else "CPU")
    policy = json.loads((tmp_path / "policies/cluster_policy_restricted.json").read_text())
    assert policy["node_type_id"]["value"] == variables["node_type"]["default"]


def test_cloud_option_is_used_for_custom_urls(tmp_path):
    config = bundle_config(tmp_path, "https://mycompany.databricks.com", cloud="gcp")
    assert config["variables"]["node_type"]["default"] == CLOUDS["gcp"][0]


@pytest.mark.parametrize("kwargs", [{"cloud": "azure"}, {"prod_host": AZURE}, {"cloud": "ibm"}, {"stg_host": "a b"}])
def test_conflicting_or_bad_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ProjectGenerator("demo", HOST, "custom", False, **kwargs)


def test_cli_environment_options(tmp_path):
    runner = CliRunner()
    args = ["-n", "demo", "-o", str(tmp_path), "-m", "nlp"]
    result = runner.invoke(main, [*args, "-w", AZURE, "--prod-host", AZURE.replace("555.", "556.")])
    assert result.exit_code == 0, result.output
    assert "Can't tell the cloud" not in result.output
    result = runner.invoke(main, [*args, "-w", "https://mycompany.databricks.com"], input="y\n")
    assert "Can't tell the cloud" in result.output
    result = runner.invoke(main, [*args, "-w", HOST, "--cloud", "gcp"])
    assert result.exit_code == 1 and "one cloud" in result.output
