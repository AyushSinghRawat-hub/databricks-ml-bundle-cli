"""CLI interface for Databricks ML Bundle generator."""

from pathlib import Path

import click

from . import __version__
from .generator import CLOUDS, NEEDS_TRAINING_CODE, ProjectGenerator


@click.command()
@click.version_option(__version__)
@click.option(
    "--name",
    "-n",
    prompt="Project name",
    help="Name of the ML project (e.g., vista-2d-segmentation)"
)
@click.option(
    "--output-dir",
    "-o",
    default=".",
    help="Output directory for the project (default: current directory)"
)
@click.option(
    "--workspace-host",
    "-w",
    prompt="Databricks workspace host",
    help="Databricks workspace URL (e.g., https://your-workspace.cloud.databricks.com)"
)
@click.option("--stg-host", help="Workspace URL for stg, if different from --workspace-host")
@click.option("--prod-host", help="Workspace URL for prod, if different from --workspace-host")
@click.option(
    "--cloud",
    type=click.Choice(list(CLOUDS)),
    help="Cloud that sets the default node type (default: read from the workspace URL)"
)
@click.option(
    "--model-type",
    "-m",
    type=click.Choice(["classification", "regression", "segmentation", "nlp", "custom"]),
    default="custom",
    help="Type of ML model (default: custom)"
)
@click.option(
    "--use-gpu",
    is_flag=True,
    default=False,
    help="Configure for GPU-based training"
)
def main(name, output_dir, workspace_host, stg_host, prod_host, cloud, model_type, use_gpu):
    """Generate a Databricks ML platform project with governance and best practices."""
    
    try:
        generator = ProjectGenerator(
            project_name=name,
            workspace_host=workspace_host,
            model_type=model_type,
            use_gpu=use_gpu,
            stg_host=stg_host,
            prod_host=prod_host,
            cloud=cloud,
        )
    except ValueError as e:
        raise click.ClickException(str(e))

    click.echo(f"🚀 Creating Databricks ML project: {name}")
    if not generator.cloud_is_known:
        click.echo("⚠️  Can't tell the cloud from the workspace URL, so using AWS node types. Set --cloud to change this.")

    project_path = Path(output_dir) / name
    if project_path.exists():
        if not click.confirm(f"Directory {project_path} already exists. Overwrite its generated files?"):
            click.echo("❌ Aborted.")
            return

    generator.generate(project_path)

    click.echo(f"✅ Successfully created project at: {project_path}")
    click.echo("\n📋 Next steps:")
    click.echo(f"1. cd {project_path}")
    click.echo("2. Set catalog and raw_table in databricks.yaml, and create the dev, stg and prod schemas (see README.md)")
    if model_type in NEEDS_TRAINING_CODE:
        click.echo("3. Write your training code in src/ds/train.py (train_model)")
    else:
        click.echo("3. Review the baseline model in src/ds/train.py")
    click.echo("4. databricks bundle validate --target dev")
    click.echo("5. databricks bundle deploy --target dev")


if __name__ == "__main__":
    main()
