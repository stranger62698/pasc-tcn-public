param(
    [string]$Python = "python"
)

& $Python "scripts\run_paper_workflow_figures.py"
exit $LASTEXITCODE
