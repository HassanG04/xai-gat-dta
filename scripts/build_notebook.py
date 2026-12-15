"""Build the self-contained, unexecuted teaching notebook from reviewed source modules."""

import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

cells = []


def add(text, code=False):
    cell = {
        "id": f"cell-{len(cells):02d}",
        "metadata": {},
        "cell_type": "code" if code else "markdown",
        "source": dedent(text).strip().splitlines(keepends=True),
    }
    if code:
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)


def section(i, title, text):
    add(f"## {i} · {title}\n\n{text}")


def bundle(*files):
    for f in files:
        src = (Path("src/xai_gat_dta") / f).read_text(encoding="utf-8")
        assert "'''" not in src
        add(
            f"# {f}\n# @title {f} — expand to inspect the Python implementation\nif DEMO:\n    write_module({f!r}, r'''{src}''')",
            True,
        )


add("""# 1 · Explainable drug–target affinity regression
**XAI-GAT-DTA**  /  GraphDTA-GAT  ·  AttentionDTA-TCBB  ·  GATv2 with multiscale CNN

Choose **Runtime → Run all** on a fresh hosted Colab CPU. This self-contained demo uses invented labels, a few simple molecules and short example sequences. Results only exercise the software. No repository sign-in, benchmark files or model weights are needed.

For private local experiments open this notebook in a fresh Jupyter kernel inside the repository. Install the documented dependencies and authenticate GitHub CLI first. Choose a dataset and one stage below. Keep saved outputs local. Never upload benchmark files, checkpoints, or executed private notebooks to hosted services.

Sources include [GraphDTA](https://doi.org/10.1093/bioinformatics/btaa921) and [AttentionDTA](https://doi.org/10.1109/TCBB.2022.3170365). The two original test protocols differ. The demo uses a shared synthetic split and cannot reproduce the papers.""")
section(
    2,
    "Runtime and dependencies",
    "The hosted path keeps the runtime's PyTorch installation. The local path uses the project's pinned environment.",
)
add(
    """
import importlib.util, json, os, sys, subprocess, tempfile
from pathlib import Path
DATASET = "synthetic" # @param ["synthetic", "davis", "kiba"]
PROTOCOL = "setting1" # @param ["setting1","tcbb"]
STAGE = "audit" # @param ["audit","cv","refit","test","explain"]
DEMO = DATASET == "synthetic"
if not DEMO and any(os.getenv(k) for k in ("COLAB_RELEASE_TAG","COLAB_GPU","COLAB_BACKEND_VERSION","XAI_HOSTED")):
    raise PermissionError("Local processing only")
os.environ["MPLBACKEND"]="Agg"
if DEMO:
    deps={"torch":"torch","torch_geometric":"torch-geometric>=2.6,<3","rdkit":"rdkit",
          "captum":"captum>=0.8","scipy":"scipy","matplotlib":"matplotlib","numpy":"numpy"}
    missing=[pkg for mod,pkg in deps.items() if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.check_call([sys.executable,"-m","pip","install","-q",*missing])
    work=Path(tempfile.mkdtemp(prefix="scratch_dta_"))
    source=work/"source"
    source.mkdir()
    def write_module(name,code):
        path=source/"xai_gat_dta"/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(code,encoding="utf-8")
        importlib.invalidate_caches()
else:
    repo=next(d for d in [Path.cwd(),*Path.cwd().parents] if (d/"configs/benchmarks.json").exists())
    os.chdir(repo)
    source=repo/"src"
    work=repo/"artifacts"/PROTOCOL
    os.environ["PYTHONPATH"]=str(source)
    def run(script,*args):
        subprocess.run([sys.executable,"scripts/"+script+".py",*args],check=True)
sys.path.insert(0,str(source))
import torch, torch_geometric, numpy as np
torch.set_num_threads(2)
print("PyTorch",torch.__version__,"PyG",torch_geometric.__version__,"outputs",work)
""",
    True,
)
section(
    3,
    "Reproducibility",
    "Training starts with fresh weights for each model, seed and fold. The demo uses seed 42. Local matched experiments repeat with 42, 123 and 2026.",
)
bundle(
    "__init__.py",
    "visualization.py",
    "training/metrics.py",
    "training/engine.py",
    "training/protocols.py",
    "training/__init__.py",
)
add(
    """
from xai_gat_dta.training import seed_everything, fit, fit_fixed_epochs, predict, regression_metrics
from xai_gat_dta.training.protocols import SEEDS, tcbb_indices
seed_everything(SEEDS[0])
""",
    True,
)
section(
    4,
    "Authorization and data integrity",
    "A local audit checks live repository visibility and the documented scope before reading benchmark data. Use the bootstrap command in the README only if the raw files are absent.",
)
bundle("data/__init__.py", "data/records.py")
add(
    """
from xai_gat_dta.data.records import DTARecord
if not DEMO:
    from xai_gat_dta.data.authorization import require_benchmark_authorization
    require_benchmark_authorization(repo,DATASET)
    if STAGE=="audit":
        for step in ("audit_splits","preprocess_data","run_eda","verify_processed_benchmark"):
            run(step,"--dataset",DATASET)
        run("check_inputs",DATASET)
        if PROTOCOL=="tcbb":
            run("tcbb",DATASET,"prepare")
else:
    drugs=["CCO","CCN","CC(=O)O","CCCl","CNC","C1CC1"]
    sequences=["ACDEFGHIK","LMNPQRST","WVYAKLC"]
    def fixture(i):
        a,b=divmod(i,3)
        return DTARecord(i,str(a),str(b),drugs[a],sequences[b],float(4+.3*a+.2*b))
    folds=[[fixture(i) for i in range(j,18,6)] for j in range(5)]
    assert len({r.sample_index for f in folds for r in f})==15
    print("Synthetic fold sizes",[len(f) for f in folds])
""",
    True,
)
section(
    5,
    "Preprocessing and exploration",
    "DAVIS uses 9 − log10(Kd in nM). KIBA uses the supplied scores. Missing pairs remain absent. Only development labels contribute to exploration.",
)
add(
    """
if DEMO:
    y=[r.affinity for f in folds for r in f]
    print("Synthetic development count, mean, range",len(y),np.mean(y),np.ptp(y))
    print("Illustrative TCBB split sizes", [list(map(len,t)) for t in tcbb_indices(list(range(18)))])
else:
    print(json.loads(Path(f"reports/data/{DATASET}_eda.json").read_text())["development_affinity"])
    print(json.loads(Path(f"reports/data/{DATASET}_processed_verification.json").read_text())["equivalent_inputs"])
""",
    True,
)
section(
    6,
    "Molecular graphs",
    "RDKit converts SMILES to atoms and directed bonds. A mapping preserves the input atom order for highlighting.",
)
bundle("features/molecular.py", "features/__init__.py")
add(
    """
from xai_gat_dta.features import gatv2_graph_from_smiles
if DEMO:
    graph=gatv2_graph_from_smiles(drugs[2])
    print("Atom and bond feature shapes",graph.x.shape,graph.edge_attr.shape)
""",
    True,
)
section(
    7,
    "Protein sequence encoding",
    "The multiscale model learns its own embedding table. Padding masks keep shorter sequences independent of the rest of each batch.",
)
bundle("data/dataset.py")
add(
    """
from torch.utils.data import DataLoader
from xai_gat_dta.data.dataset import DTADataset,collate_dta
def loader(rows,name,shuffle=False):
    ds=DTADataset(rows,representation_schema(name))
    return DataLoader(ds,batch_size=4,shuffle=shuffle,collate_fn=collate_dta)
if DEMO:
    batch=DTADataset(folds[0],"gatv2")
    print(collate_dta([batch[i] for i in range(3)])["protein_mask"])
""",
    True,
)
section(
    8,
    "GraphDTA-GAT",
    "A graph attention encoder and fixed-length protein CNN feed a scalar regression head.",
)
bundle("models/graphdta.py")
section(
    9,
    "AttentionDTA-TCBB",
    "Sequence CNNs encode the SMILES and protein inputs. Two-sided attention weights both representations. Original-order TCBB comparisons require independent verification and permission.",
)
bundle("models/attentiondta.py")
section(
    10,
    "Proposed GATv2-CNN",
    "Three edge-aware graph attention layers combine with parallel protein filters of widths 3, 5 and 7. Masked mean and maximum pooling feed an unconstrained prediction.",
)
bundle("models/gatv2_dta.py", "models/factory.py", "models/__init__.py")
add(
    """
from xai_gat_dta.models import build_dta_model,representation_schema
names=("graphdta-gat","attentiondta","gatv2")
for name in names:
    print(name,sum(p.numel() for p in build_dta_model(name).parameters()))
""",
    True,
)
section(
    11,
    "Training and early stopping",
    "Minimize MSE. Keep the epoch with the lowest validation error. Two epochs keep this example short.",
)
add(
    """
from contextlib import redirect_stdout
from io import StringIO
def validate(name,i):
    seed_everything(42)
    train=[r for j,f in enumerate(folds) if j!=i for r in f]
    with redirect_stdout(StringIO()):
        history=fit(build_dta_model(name),loader(train,name,True),loader(folds[i],name),
                    work/name/f"fold_{i}",epochs=2,patience=1,seed=42,device="cpu",
                    learning_rate=5e-5 if name=="attentiondta" else 5e-4)
    return min(history,key=lambda e:e["validation_mse"])["epoch"]
""",
    True,
)
section(
    12,
    "Five-fold validation and refit",
    "Select the median best epoch and refit from scratch. The local runner separates CV, refit and final test into explicit stages. Setting 1 pairs GraphDTA with GATv2. The TCBB comparison stays separate.",
)
add(
    """
if DEMO:
    models={}
    for name in names:
        epochs=[validate(name,i) for i in range(5)]
        print(name,"synthetic best epochs",epochs)
        seed_everything(42)
        models[name]=build_dta_model(name)
        with redirect_stdout(StringIO()):
            fit_fixed_epochs(models[name],loader([r for f in folds for r in f],name,True),work/name/"refit",
                             epochs=int(np.median(epochs)),seed=42,device="cpu",
                             learning_rate=5e-5 if name=="attentiondta" else 5e-4)
elif STAGE in ("cv","refit"):
    if PROTOCOL=="tcbb":
        if STAGE=="refit":
            raise ValueError("TCBB retains validation-selected weights in each outer fold")
        run("tcbb",DATASET,"fit")
    else:
        run("setting1",DATASET,STAGE)
""",
    True,
)
section(
    13,
    "Independent evaluation",
    "Synthetic holdout results are only software checks. Never tune a model from final test results.",
)
add(
    """
results={}
if DEMO:
    holdout=[fixture(i) for i in (5,11,17)]
    for name,model in models.items():
        actual,predicted,_=predict(model,loader(holdout,name),device="cpu")
        results[name]=regression_metrics(actual,predicted)
elif STAGE=="test":
    run(PROTOCOL,DATASET,"test")
    for p in (work/DATASET).rglob("test.metrics.json"):
        results[str(p.relative_to(work))]=json.loads(p.read_text())
if results:
    print("Synthetic demonstration" if DEMO else f"Frozen {PROTOCOL} results")
    print(f"{'Model':32}   RMSE     MSE     MAE      CI      R²")
    for name,row in results.items():
        print(f"{name:32}",*(f"{row[k]:7.3f}" for k in ("rmse","mse","mae","ci","r2")))
""",
    True,
)
section(
    14,
    "Integrated Gradients and grouped SHAP",
    "Keep topology fixed and interpolate continuous inputs. Sample group orders for BRICS fragments, individual atoms when no cut exists, available bond features and residue windows. Compare top, bottom and random masking effects. The short demo uses a small integration budget.",
)
bundle("explain/grouped.py", "explain/ig.py", "explain/__init__.py", "explain/pair.py")
add(
    """
from xai_gat_dta.explain.pair import explain_pair
if DEMO:
    diagnostics={name:explain_pair(model,name,holdout[0],work/name/"xai",steps=24,permutations=3,window=4)
                 for name,model in models.items()}
    for name,d in diagnostics.items():
        print(name,{k:round(d[k],5) for k in ("ig_delta","shap_delta","repeat_mean_abs_difference","top_change","random_change","bottom_change")})
elif STAGE=="explain" and PROTOCOL=="tcbb":
    run("tcbb",DATASET,"explain")
elif STAGE=="explain":
    # The private file contains preselected sample indices and reviewed mapping evidence.
    cases=json.loads((work/DATASET/"cases.json").read_text())
    for case in cases:
        for seed,name in [(s,m) for s in SEEDS for m in ("graphdta-gat","gatv2")]:
            folder=work/DATASET/str(seed)/name
            run("explain",DATASET,"--model",name,"--checkpoint",folder/"refit/final.pt",
                "--sample-index",str(case["sample_index"]),"--evidence",case["evidence"],
                "--output-dir",folder/"xai"/str(case["sample_index"]))
""",
    True,
)
section(
    15,
    "Attribution maps",
    "Red indicates a positive contribution and blue a negative one. Protein indices in the heatmap start at zero. Unobserved atoms and SMILES syntax contributions are recorded separately.",
)
add(
    """
from IPython.display import Image,display
paths=[work/name/"xai" for name in names] if DEMO else list((work/DATASET).rglob("xai/*")) if STAGE=="explain" else []
for path in paths:
    print(path.relative_to(work))
    for filename in ("molecule_ig.png","protein_ig.png","shap.png"):
        display(Image(filename=str(path/filename),width=520))
""",
    True,
)
section(
    16,
    "Biological validation and export",
    "Only reviewed structure and sequence mappings qualify. The local run compares high-attribution positions with mapped contacts and a random baseline. Synthetic examples have no biological ground truth. Keep private artifacts off cloud storage.",
)
add(
    """
for path in paths:
    report=json.loads((path/"diagnostics.json").read_text())
    print(report.get("biological_validation","Synthetic example only. No biological claim."))
if DEMO:
    import shutil
    (work/"synthetic_metrics.json").write_text(json.dumps(results,indent=2))
    export=work/"figures"
    export.mkdir(exist_ok=True)
    for path in paths:
        for item in path.glob("*.png"):
            shutil.copyfile(item,export/(path.parent.name+"_"+item.name))
    shutil.copyfile(work/"synthetic_metrics.json",export/"synthetic_metrics.json")
    print("Synthetic charts and metrics",shutil.make_archive(str(work/"demo"),"zip",export))
else:
    print("Local outputs",work)
""",
    True,
)

out = Path("notebooks/XAI_GAT_DTA_Regression.ipynb")
out.parent.mkdir(exist_ok=True)
out.write_text(
    json.dumps(
        {
            "cells": cells,
            "metadata": {
                "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        },
        ensure_ascii=False,
        indent=1,
    )
    + "\n",
    encoding="utf-8",
)
subprocess.run([sys.executable, "-m", "ruff", "check", "--fix", str(out)], check=True)
