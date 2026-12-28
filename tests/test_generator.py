import json
import re

import pytest
import yaml
from click.testing import CliRunner

from databricks_ml_bundle import __version__
from databricks_ml_bundle.cli import main
from databricks_ml_bundle.generator import FILES, METRICS, ProjectGenerator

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
