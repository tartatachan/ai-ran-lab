"""Audit all raw jobs and compute the preregistered comparisons."""
from studies.online_budget.review import main
from . import run

if __name__ == "__main__":
    main(study=run)
