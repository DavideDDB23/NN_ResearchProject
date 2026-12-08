# Colab script for the ImageNet check: frozen ResNet-50 (IMAGENET1K_V1) with 8 linear heads trained on ImageNet train
# (with --train) or on half of ImageNet val (without --train), evaluated on clean val and 4 ImageNet-C corruptions at
# severity 3. Unzip the resulting imagenet_results.zip archive into outputs/reality_check/imagenet/.
#
# Local smoke test without ImageNet data:
#   python scripts/05_reality_check/imagenet_colab.py --fake 32 --out /tmp/test_imagenet --device cpu

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

# Compatibility shim for imagecorruptions on NumPy 2.x
if not hasattr(np, "float_"):
    np.float_ = np.float64

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from imagenet_exits import EXIT_BLOCKS, N_CLASSES, ResNet50Exits, mac_fractions

CORRUPTIONS = ["gaussian_noise", "defocus_blur", "fog", "jpeg_compression"]
SEVERITY, EPS = 3, 0.05
N_TRAIN_HALF, N_HELD_OUT = 25000, 2500
N_HELD_OUT_TRAIN, MIN_CLASSES = 10000, 990
WNID = re.compile(r"n\d{8}")
LAMBDAS = np.concatenate([[1.0], 1.0 - np.logspace(-4, 0, 200)])
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CROP = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
NORMALIZE = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class ValImages(Dataset):
    # Recursively loads ImageNet images and maps each WordNet ID (nXXXXXXXX) from folder or filename to 0..999
    def __init__(self, root, wnid_to_idx=None, max_images=None):
        files = []
        for dirpath, _, names in os.walk(root):
            for name in names:
                if name.lower().endswith((".jpeg", ".jpg", ".png")):
                    files.append(os.path.join(dirpath, name))
        files.sort()

        def extract_wnid(path):
            match = WNID.search(os.path.basename(os.path.dirname(path))) or WNID.search(os.path.basename(path))
            return match.group(0) if match else None

        ids = [extract_wnid(path) for path in files]
        keep = [
            index for index, wnid in enumerate(ids)
            if wnid is not None and (wnid_to_idx is None or wnid in wnid_to_idx)
        ]
        if max_images is not None and len(keep) > max_images:
            keep = sorted(np.random.default_rng(0).choice(keep, max_images, replace=False).tolist())
        self.files = [files[index] for index in keep]
        ids = [ids[index] for index in keep]
        self.wnids = sorted(set(ids))
        self.wnid_to_idx = wnid_to_idx or {wnid: index for index, wnid in enumerate(self.wnids)}
        self.labels = [self.wnid_to_idx[wnid] for wnid in ids]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            return image.convert("RGB"), self.labels[index]


class Domain(Dataset):
    # Applies standard ImageNet 256->224 crop, optional deterministic ImageNet-C corruption, and normalization
    def __init__(self, source, corruption=None, fake=False):
        self.source = source
        self.corruption = corruption
        self.fake = fake

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        image, label = self.source[index]
        image = CROP(image.convert("RGB"))
        if self.corruption is not None:
            np.random.seed(index)
            array = np.asarray(image)
            try:
                from imagecorruptions import corrupt
                array = corrupt(array, corruption_name=self.corruption, severity=SEVERITY)
            except ImportError:
                if not self.fake:
                    raise
                array = np.clip(array + np.random.normal(0, 20, array.shape), 0, 255)
            image = Image.fromarray(np.uint8(np.clip(array, 0, 255)))
        return NORMALIZE(image), label


def make_fake_dataset(n_images, seed):
    return datasets.FakeData(n_images, (3, 256, 320), N_CLASSES, random_offset=seed)


def sources(args):
    # Load ImageNet val (50,000 images, 1,000 classes) and optional ImageNet train subset (for --train runs)
    if args.fake:
        train = make_fake_dataset(4 * args.fake, 3) if args.train else None
        return make_fake_dataset(2 * args.fake, 0), train
    val = ValImages(args.val)
    if len(val.wnids) != N_CLASSES or len(val) != 50000:
        raise SystemExit(f"ImageNet val: found {len(val)} images of {len(val.wnids)} classes, expected 50000 of 1000")
    train = None
    if args.train:
        train = ValImages(args.train, val.wnid_to_idx, args.max_train)
        n_classes = len(set(train.labels))
        print(f"ImageNet train: {len(train)} images of {n_classes} classes", flush=True)
        if n_classes < MIN_CLASSES:
            raise SystemExit(f"STOP: train block covers only {n_classes} of 1000 classes.")
    return val, train


def halves(n_images, fake):
    # Fixed 50/50 split of ImageNet val: first half trains heads (if no --train), second half is always held out
    order = np.random.default_rng(0).permutation(n_images)
    split_point = n_images // 2 if fake else N_TRAIN_HALF
    return order[:split_point], order[split_point:]


def make_loader(dataset, args):
    return DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                      pin_memory=args.device == "cuda")


def autocast(args):
    return torch.autocast("cuda", dtype=torch.float16, enabled=args.device == "cuda")


@torch.no_grad()
def extract(model, dataset, args):
    # Extract and concatenate the 8 frozen backbone features once in float16 so head training runs in seconds
    total_dim = sum(head.in_features for head in model.heads)
    features = np.empty((len(dataset), total_dim), np.float16)
    labels = np.empty(len(dataset), np.int64)
    offset = 0
    for batch_images, batch_labels in make_loader(dataset, args):
        with autocast(args):
            head_features, _ = model.features(batch_images.to(args.device, non_blocking=True))
        batch_size = len(batch_labels)
        features[offset:offset + batch_size] = torch.cat(head_features, dim=1).half().cpu().numpy()
        labels[offset:offset + batch_size] = batch_labels.numpy()
        offset += batch_size
    return features, labels


def train_heads(model, features, labels, args):
    # Train each of the 8 linear heads independently with Adam, keeping the epoch with best held-out accuracy
    dims = [head.in_features for head in model.heads]
    ends = np.cumsum(dims)
    if args.fake:
        n_held_out = max(1, min(len(labels) - 1, len(labels) // 5))
    else:
        n_held_out = N_HELD_OUT_TRAIN if args.train else N_HELD_OUT
    order = torch.as_tensor(np.random.default_rng(0).permutation(len(labels)))
    store = args.device if args.device == "cuda" else "cpu"
    all_features = torch.as_tensor(features).to(store)
    all_labels = torch.as_tensor(labels, dtype=torch.long).to(store)
    train_x = all_features[order[n_held_out:]]
    train_y = all_labels[order[n_held_out:]]
    val_x = all_features[order[:n_held_out]]
    val_y = all_labels[order[:n_held_out]]
    del all_features
    log = []
    for head_index, head in enumerate(model.heads):
        col_start = ends[head_index] - dims[head_index]
        col_end = ends[head_index]
        head = head.to(args.device)
        optimizer = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
        best_acc = -1.0
        best_state = None
        best_epoch = 0
        generator = torch.Generator().manual_seed(head_index)
        for epoch in range(1, args.epochs + 1):
            batch_order = torch.randperm(len(train_y), generator=generator).to(store)
            for start in range(0, len(batch_order), 512):
                batch_indices = batch_order[start:start + 512]
                batch_inputs = train_x[batch_indices, col_start:col_end].to(args.device).float()
                batch_targets = train_y[batch_indices].to(args.device)
                loss = F.cross_entropy(head(batch_inputs), batch_targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                val_inputs = val_x[:, col_start:col_end].to(args.device).float()
                val_acc = (head(val_inputs).argmax(1) == val_y.to(args.device)).float().mean().item()
            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch
                best_state = {name: parameter.detach().cpu().clone() for name, parameter in head.state_dict().items()}
        head.load_state_dict(best_state)
        log.append({
            "exit": head_index + 1,
            "block": EXIT_BLOCKS[head_index],
            "held_out_accuracy": round(best_acc, 4),
            "epochs": best_epoch,
        })
        print(f"head {head_index + 1} (block {EXIT_BLOCKS[head_index]}): "
              f"held-out acc {best_acc:.4f} at epoch {best_epoch}", flush=True)
    return log


@torch.no_grad()
def logits_of(model, dataset, args):
    # Forward pass collecting (N, 9, 1000) float16 logits and ground-truth labels
    batches = []
    labels = []
    for batch_images, batch_labels in make_loader(dataset, args):
        with autocast(args):
            batches.append(model(batch_images.to(args.device, non_blocking=True)).half().cpu())
        labels.append(batch_labels)
    return torch.cat(batches), torch.cat(labels).numpy()


def tables(logits, scale=None, bias=None):
    # Max-softmax scores of heads 1..8 and argmax predictions of all 9 exits (optionally after vector scaling)
    values = logits.float()
    if scale is not None:
        values = torch.cat([values[:, :8] * scale[None] + bias[None], values[:, 8:]], dim=1)
    probabilities = F.softmax(values, dim=2)
    return probabilities[:, :8].max(dim=2).values, values.argmax(dim=2)


def oracle_savings(scores, predictions, fractions):
    # Best MAC savings over LAMBDAS subject to empirical consistency risk <= EPS
    best = -float("inf")
    for threshold in LAMBDAS:
        above = scores > float(threshold)
        exits = torch.where(
            above.any(dim=1),
            above.float().argmax(dim=1),
            torch.full_like(above[:, 0], 8, dtype=torch.long),
        )
        if (predictions.gather(1, exits[:, None])[:, 0] != predictions[:, 8]).float().mean().item() <= EPS:
            best = max(best, 1.0 - fractions[exits].mean().item())
    return best


def fit_vector_scaling_gpu(logits, max_iter=100):
    # Fit per-class scale and bias for heads 1..8 by KL distillation towards exit 9 on GPU
    teacher = F.softmax(logits[:, 8].float(), dim=1)
    n_classes = logits.shape[2]
    scales = torch.ones(8, n_classes, device=logits.device)
    biases = torch.zeros(8, n_classes, device=logits.device)
    for head_index in range(8):
        head_logits = logits[:, head_index].float()
        scale = torch.ones(n_classes, device=logits.device, requires_grad=True)
        bias = torch.zeros(n_classes, device=logits.device, requires_grad=True)
        optimizer = torch.optim.LBFGS([scale, bias], max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = F.kl_div(F.log_softmax(head_logits * scale + bias, dim=1), teacher, reduction="batchmean")
            loss.backward()
            return loss

        optimizer.step(closure)
        scales[head_index] = scale.detach()
        biases[head_index] = bias.detach()
    return scales, biases


def maps_test(logits, fractions, device):
    # 2-fold check of per-class vector-scaling maps on a shifted domain (fitted on half or 3,000 images)
    order = np.random.default_rng(1).permutation(len(logits))
    folds = [torch.as_tensor(order[:len(order) // 2]), torch.as_tensor(order[len(order) // 2:])]
    results = {"plain": [], "maps_half": [], "maps_3000": []}
    for fit_indices, eval_indices in [(folds[0], folds[1]), (folds[1], folds[0])]:
        eval_logits = logits[eval_indices].to(device)
        scores, predictions = tables(eval_logits)
        results["plain"].append(oracle_savings(scores, predictions, fractions))
        for key, rows in [("maps_half", fit_indices), ("maps_3000", fit_indices[:3000])]:
            scale, bias = fit_vector_scaling_gpu(logits[rows].to(device))
            scores, predictions = tables(eval_logits, scale, bias)
            results[key].append(oracle_savings(scores, predictions, fractions))
    return {key: round(float(np.mean(values)), 4) for key, values in results.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val", default="/content/val")
    parser.add_argument("--train", default=None)
    parser.add_argument("--max-train", type=int, default=200000)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--fake", type=int, default=0)
    args = parser.parse_args()
    if args.fake:
        if args.fake < 2:
            raise SystemExit("--fake must be at least 2 so train/val and 2-fold splits are non-empty")
        args.workers, args.batch, args.epochs = 0, 16, 2
    os.makedirs(os.path.join(args.out, "tables"), exist_ok=True)
    start_time = time.time()
    torch.manual_seed(0)
    model = ResNet50Exits(pretrained=not args.fake).eval()
    fraction_list, _ = mac_fractions(model)
    fractions = torch.tensor(fraction_list, device=args.device)
    model.to(args.device)
    val, train = sources(args)
    train_indices, eval_indices = halves(len(val), args.fake)
    np.save(os.path.join(args.out, "split_eval_indices.npy"), eval_indices)

    # Train the 8 linear heads once on ImageNet train (if --train) or on the first half of ImageNet val
    heads_path = os.path.join(args.out, "heads.pt")
    if not os.path.exists(heads_path):
        heads_data = Domain(train) if train is not None else Domain(Subset(val, train_indices))
        features, labels = extract(model, heads_data, args)
        log = train_heads(model, features, labels, args)
        torch.save({name: value.cpu() for name, value in model.heads.state_dict().items()}, heads_path)
        with open(os.path.join(args.out, "heads_log.json"), "w") as f:
            json.dump(log, f, indent=1)
        del features
    model.heads.load_state_dict(torch.load(heads_path, map_location="cpu", weights_only=True))
    model.to(args.device).eval()

    # Evaluate on the held-out half of ImageNet val (clean + 4 ImageNet-C corruptions at severity 3)
    domains = {"clean": Domain(Subset(val, eval_indices))}
    for corruption in CORRUPTIONS:
        domains[f"{corruption}_{SEVERITY}"] = Domain(
            Subset(val, eval_indices), corruption=corruption, fake=bool(args.fake)
        )
    for name, dataset in domains.items():
        table_path = os.path.join(args.out, "tables", f"{name}.npz")
        if os.path.exists(table_path):
            continue
        domain_start = time.time()
        logits, labels = logits_of(model, dataset, args)
        scores, predictions = tables(logits.to(args.device))
        accuracies = (logits.float().argmax(-1).numpy() == labels[:, None]).mean(axis=0)
        summary = {
            "n": int(len(labels)),
            "seconds": round(time.time() - domain_start, 1),
            "accuracy_per_exit": [round(float(accuracy), 4) for accuracy in accuracies],
            "oracle_savings": round(oracle_savings(scores, predictions, fractions), 4),
        }
        if name != "clean":
            summary["maps"] = maps_test(logits, fractions, args.device)
        np.savez_compressed(
            table_path,
            scores=scores.cpu().numpy().astype(np.float16),
            preds=predictions.cpu().numpy().astype(np.int16),
            labels=labels.astype(np.int16),
        )
        with open(os.path.join(args.out, f"summary_{name}.json"), "w") as f:
            json.dump(summary, f, indent=1)
        print(f"{name}: {summary}", flush=True)
        del logits
    with open(os.path.join(args.out, "mac_fractions.json"), "w") as f:
        json.dump([round(float(value), 4) for value in fraction_list], f)
    print(f"done in {time.time() - start_time:.0f} s", flush=True)


if __name__ == "__main__":
    main()
