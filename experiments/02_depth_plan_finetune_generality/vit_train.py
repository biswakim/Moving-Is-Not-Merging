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
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
data = V.load_data(a.data, a.dataset)
ov = V.model_overrides(a.dataset, a.width)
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
    model = V.build_vit_parent(a.config, **ov)
    model.load_state_dict(torch.load(a.init, map_location="cpu"))
    print(f"{name}: fine-tuning {a.epochs} epochs on {dev}", flush=True)
    model, accs = V.fine_tune(model, data, dev, epochs=a.epochs, lr=a.lr or 3e-4, seed=a.seed, log=log, bs=a.bs)
    acc = accs[-1]
    meta = {"config": a.config, "seed": a.seed, "epochs": a.epochs, "accs": accs, "test_acc": acc}
if a.mode == "train":
    torch.save(model.state_dict(), os.path.join(a.out, name + ".pth.tmp"))
    os.replace(os.path.join(a.out, name + ".pth.tmp"), os.path.join(a.out, name + ".pth"))
meta["minutes"] = round((time.time() - t0) / 60, 1)
with open(os.path.join(a.out, name + ".done"), "w") as f:
    json.dump(meta, f)
print(f"{name}: final test acc {acc:.2f}% in {(time.time() - t0) / 60:.1f} min", flush=True)
