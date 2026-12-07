# Rebuilds notebooks/colab_imagenet.ipynb from imagenet_exits.py and imagenet_colab.py.
# Usage: python scripts/05_reality_check/imagenet_make_notebook.py

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "notebooks", "colab_imagenet.ipynb")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def main():
    with open(os.path.join(HERE, "imagenet_exits.py")) as f:
        exits = f.read()
    with open(os.path.join(HERE, "imagenet_colab.py")) as f:
        script = f.read()
    cells = [
        md("""
# ImageNet reality check (frozen ResNet-50 + 8 linear heads)

Run all cells on a Colab GPU runtime (requires a Hugging Face token with access to `ILSVRC/imagenet-1k`).
Unzip the downloaded `imagenet_risultati.zip` into `outputs/reality_check/imagenet/`.
To train the heads on half of ImageNet val instead of train, drop `--train /content/train` in the run cell (`!cd /content && python colab_imagenet.py ...`).
"""),
        code("!nvidia-smi --query-gpu=name --format=csv,noheader\n!pip -q install imagecorruptions huggingface_hub"),
        code("from getpass import getpass\nfrom huggingface_hub import login\nlogin(token=getpass('Hugging Face token: '))"),
        code("""
import os, tarfile
from huggingface_hub import hf_hub_download, list_repo_files
os.makedirs("/content/val", exist_ok=True)
repo = "ILSVRC/imagenet-1k"
files = list_repo_files(repo, repo_type="dataset")
tars = [f for f in files if "val" in f.lower() and f.endswith((".tar.gz", ".tar"))]
shards = [f for f in files if "valid" in f.lower() and f.endswith(".parquet")]
if tars:
    for f in tars:
        path = hf_hub_download(repo, f, repo_type="dataset", local_dir="/content/hf")
        with tarfile.open(path) as t:
            t.extractall("/content/val", filter="data")
        os.remove(path)
elif shards:
    import pandas as pd
    classes = {}
    exec(open(hf_hub_download(repo, "classes.py", repo_type="dataset")).read(), classes)
    wnids = list(classes["IMAGENET2012_CLASSES"].keys())
    k = 0
    for f in shards:
        df = pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", local_dir="/content/hf"))
        for _, row in df.iterrows():
            folder = os.path.join("/content/val", wnids[int(row["label"])])
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, f"val_{k:05d}.JPEG"), "wb") as out:
                out.write(row["image"]["bytes"])
            k += 1
print("ImageNet val images:", sum(len(fs) for _, _, fs in os.walk("/content/val")))
"""),
        code("""
import subprocess
try:
    p = hf_hub_download("vaishaal/ImageNetV2", "imagenetv2-matched-frequency.tar.gz", repo_type="dataset")
    with tarfile.open(p) as t:
        t.extractall("/content", filter="data")
    print("ImageNet-V2 ok")
except Exception as e:
    print("ImageNet-V2 skipped:", e)
r = subprocess.run("wget -q https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar -O /content/imagenet-r.tar"
                   " && tar -xf /content/imagenet-r.tar -C /content && rm /content/imagenet-r.tar", shell=True)
print("ImageNet-R ok" if r.returncode == 0 else "ImageNet-R skipped")
"""),
        code("""
os.makedirs("/content/train", exist_ok=True)
train_tars = sorted(f for f in files if "train" in f.lower() and f.endswith((".tar.gz", ".tar")))
train_shards = sorted(f for f in files if "train" in f.lower() and f.endswith(".parquet"))
k = 0
if train_tars:
    path = hf_hub_download(repo, train_tars[0], repo_type="dataset", local_dir="/content/hf")
    with tarfile.open(path) as t:
        for m in t:
            if m.isfile() and m.name.lower().endswith((".jpeg", ".jpg")):
                m.name = os.path.basename(m.name)
                t.extract(m, "/content/train", filter="data")
                k += 1
                if k >= 200000:
                    break
    os.remove(path)
elif train_shards:
    import pandas as pd
    if "wnids" not in globals():
        classes = {}
        exec(open(hf_hub_download(repo, "classes.py", repo_type="dataset")).read(), classes)
        wnids = list(classes["IMAGENET2012_CLASSES"].keys())
    for f in train_shards:
        df = pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", local_dir="/content/hf"))
        for _, row in df.iterrows():
            with open(os.path.join("/content/train", f"train_{k:06d}_{wnids[int(row['label'])]}.JPEG"), "wb") as out:
                out.write(row["image"]["bytes"])
            k += 1
        if k >= 200000:
            break
print("ImageNet train images extracted:", k)
"""),
        code("%%writefile /content/imagenet_exits.py\n" + exits),
        code("%%writefile /content/colab_imagenet.py\n" + script),
        code("!cd /content && python colab_imagenet.py --val /content/val --train /content/train "
             "--v2 /content/imagenetv2-matched-frequency-format-val --r /content/imagenet-r --out /content/risultati"),
        code("import shutil\nfrom google.colab import files\n"
             "shutil.make_archive('/content/imagenet_risultati', 'zip', '/content/risultati')\n"
             "files.download('/content/imagenet_risultati.zip')"),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("written", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
