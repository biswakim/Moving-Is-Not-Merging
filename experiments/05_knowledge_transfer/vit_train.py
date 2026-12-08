"""Train one ViT parent, or fine-tune one saved child, with the paper's recipe.
Called as a subprocess by the notebooks (one per GPU). Writes <out>/<name>.pth
atomically, then <out>/<name>.done (JSON) -- only completed runs count."""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vit_lib as V

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["train", "finetune"], default="train")
ap.add_argument("--config", required=True)            # VIT_CONFIGS key (A, B-12, ...)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--epochs", type=int, required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--dataset", default="cifar100", choices=list(V.DATASETS))
ap.add_argument("--width", default="base", choices=list(V.WIDTHS))
ap.add_argument("--out", required=True)
ap.add_argument("--name", default=None)
ap.add_argument("--init", default=None)                # finetune: state dict of the child
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--bs", type=int, default=128)        # paper: 128
ap.add_argument("--anneal", default=None)              # finetune: {param name: total delta} added gradually
ap.add_argument("--anneal_epochs", type=float, default=1.0)
ap.add_argument("--subset", default=None)              # train: .pt LongTensor of class ids to train on
ap.add_argument("--groups", default=None)
ap.add_argument("--train_frac", type=float, default=1.0)   # stratified fraction of the training images per class
ap.add_argument("--subset_seed", type=int, default=0)
ap.add_argument("--train_only", default=None)          # finetune: comma-separated parameter-name prefixes to train (rest frozen)              # .pt LongTensor: group id of every class (per-group accuracy)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
data = V.load_data(a.data, a.dataset)
ov = V.model_overrides(a.dataset, a.width)
if a.subset:
    # class-split parents: train only on these classes; the test set stays the full one
    keep = torch.isin(data["train_y"], torch.load(a.subset))
    data["train_x"], data["train_y"] = data["train_x"][keep], data["train_y"][keep]
    print(f"training subset: {int(keep.sum())} images of {len(torch.load(a.subset))} classes", flush=True)
if a.train_frac < 1.0:
    # low-data regime: the same images per class for every child of a pair (seeded)
    g = torch.Generator().manual_seed(a.subset_seed)
    idx = []
    for c in torch.unique(data["train_y"]).tolist():
        ic = torch.nonzero(data["train_y"] == c).flatten()
        k = max(1, int(round(a.train_frac * ic.numel())))
        idx.append(ic[torch.randperm(ic.numel(), generator=g)[:k]])
    idx = torch.cat(idx)
    data["train_x"], data["train_y"] = data["train_x"][idx], data["train_y"][idx]
    print(f"low-data fine-tuning: {idx.numel()} training images ({a.train_frac:.0%} per class)", flush=True)
GROUP_ACCS = []
if a.groups:
    # record accuracy per class group at every evaluation (wraps the module's evaluate)
    _group_of = torch.load(a.groups)
    _evaluate = V.evaluate

    def _evaluate_groups(model, data, device, bs=1000, return_preds=False):
        acc, p = _evaluate(model, data, device, bs=bs, return_preds=True)
        g = _group_of[data["test_y"]]
        ok = (p == data["test_y"])
        GROUP_ACCS.append([round(100.0 * float(ok[g == k].float().mean()), 3) for k in range(int(_group_of.max()) + 1)])
        return (acc, p) if return_preds else acc
    V.evaluate = _evaluate_groups
t0 = time.time()
log = lambda m: print(m, flush=True)
if a.mode == "train":
    name = a.name or f"Parent_{a.config}_seed{a.seed}"
    print(f"{name}: {a.epochs} epochs on {dev}", flush=True)
    model, acc = V.train_parent(a.config, a.seed, a.epochs, data, dev, log=log, bs=a.bs, lr=a.lr or 1e-3,
                                overrides=ov)
    meta = {"config": a.config, "seed": a.seed, "epochs": a.epochs, "test_acc": acc,
            "dataset": a.dataset, "width": a.width}
else:
    name = a.name
    if a.config == "stitch":
        import split_lib  # noqa: F401  (the pickled StitchedNet class)
        model = torch.load(a.init, map_location="cpu", weights_only=False)
    else:
        model = V.build_vit_parent(a.config, **ov)
        model.load_state_dict(torch.load(a.init, map_location="cpu"))
    if a.train_only:
        keep = tuple(a.train_only.split(","))
        for k_, p_ in model.named_parameters():
            p_.requires_grad_(k_.startswith(keep))
        print(f"training only {sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)} parameters ({a.train_only})", flush=True)
    print(f"{name}: fine-tuning {a.epochs} epochs on {dev}", flush=True)
    hook = None
    if a.anneal:
        delta = torch.load(a.anneal, map_location="cpu")
        params = dict(model.named_parameters())
        state = {"step": 0, "total": None}

        def hook(m, steps_per_epoch):
            # transport-annealed fusion: move the weights along the fixed Bures directions in equal
            # increments over the first `anneal_epochs` epochs, while fine-tuning continues
            if state["total"] is None:
                state["total"] = max(1, int(round(a.anneal_epochs * steps_per_epoch)))
                for k in delta:
                    delta[k] = delta[k].to(next(m.parameters()).device, torch.float32) / state["total"]
            if state["step"] < state["total"]:
                with torch.no_grad():
                    for k, d in delta.items():
                        params[k].add_(d)
            state["step"] += 1
        print(f"{name}: annealing {len(delta)} tensors over {a.anneal_epochs} epoch(s)", flush=True)
    model, accs = V.fine_tune(model, data, dev, epochs=a.epochs, lr=a.lr or 3e-4, seed=a.seed, log=log, bs=a.bs,
                              step_hook=hook)
    acc = accs[-1]
    meta = {"config": a.config, "seed": a.seed, "epochs": a.epochs, "accs": accs, "test_acc": acc}
if a.mode == "train":
    torch.save(model.state_dict(), os.path.join(a.out, name + ".pth.tmp"))
    os.replace(os.path.join(a.out, name + ".pth.tmp"), os.path.join(a.out, name + ".pth"))
if GROUP_ACCS:
    meta["group_accs"] = GROUP_ACCS
meta["minutes"] = round((time.time() - t0) / 60, 1)
with open(os.path.join(a.out, name + ".done"), "w") as f:
    json.dump(meta, f)
print(f"{name}: final test acc {acc:.2f}% in {(time.time() - t0) / 60:.1f} min", flush=True)
