"""Run the fixed D2 suite. Scoring stays separate until explicitly requested."""
import argparse
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--run",required=True)
cli.add_argument("--version",default="synthetic")
cli.add_argument("--device",default="cuda",choices=["cpu","cuda"])
cli.add_argument("--batch",default=2,type=int)
cli.add_argument("--epochs",required=True,type=int)
cli.add_argument("--resume",action="store_true")
cli.add_argument("--next-fold",action="store_true")
cli.add_argument("--finish",action="store_true",help="Score frozen predictions, then refit")
cli.add_argument("--core", action="store_true", help="Four comparisons, seed 17")
cli.add_argument("--demo", action="store_true", help="Small synthetic five-fold run through verified export")
a = cli.parse_args()
if a.demo and (a.version != "synthetic" or a.next_fold or a.resume or a.finish):
    cli.error("Demo requires a new synthetic run")


def run(*args):
    subprocess.run([sys.executable,*args,"--run",a.run],cwd=root,check=True)


if not a.finish:
    mode = "smoke" if a.version=="synthetic" else "real"
    extra = (["--resume"] if a.resume else []) + (["--next-fold"] if a.next_fold else [])
    if a.demo:
        extra += ["--limit", "6"]
    models = ["--core"] if a.core or a.demo else ["--seeds","17","29","43"]
    run("-m","src.forecast.d2","fit","--mode",mode,"--version",a.version,"--device","cpu" if a.demo else a.device,
        "--batch",str(a.batch),"--epochs",str(a.epochs),"--folds","1","2","3","4","5",
        *models,*extra)
if a.finish or a.demo:
    run("-m","src.forecast.d3","refit")
    run("tools/d2_summary.py")
    run("tools/d2_analysis.py")
    if a.demo:
        run("-m","src.forecast.d3","export")
        run("-m","src.forecast.d3","verify")
