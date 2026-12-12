import subprocess
import sys


def run_script(script_name):
    print(f"\nRunning {script_name}...")

    subprocess.run(
        [sys.executable, f"src/{script_name}"],
        check=True
    )


def run_pipeline():
    scripts = [
        "download_dataset.py",
        "inspect_dataset.py",
        "dataset_summary.py",
        "target_analysis.py"
    ]

    for script in scripts:
        run_script(script)

    print("\nDATASET PIPELINE COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    run_pipeline()