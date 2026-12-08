"""Train one ViT parent with the paper's recipe; called once per parent by the notebook.
Writes <out>/<name>.pth atomically, then <out>/<name>.done (JSON) -- only completed runs count."""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vit_lib as V

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--epochs", type=int, required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--bs", type=int, default=128)   # paper: 128
a = ap.parse_args()

name = f"Parent_{a.config}_seed{a.seed}"
dev = "cuda" if torch.cuda.is_available() else "cpu"
data = V.load_cifar(a.data)
t0 = time.time()
print(f"{name}: {a.epochs} epochs on {dev} ({torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'})", flush=True)
model, acc = V.train_parent(a.config, a.seed, a.epochs, data, dev, log=lambda m: print(m, flush=True), bs=a.bs)
torch.save(model.state_dict(), os.path.join(a.out, name + ".pth.tmp"))
os.replace(os.path.join(a.out, name + ".pth.tmp"), os.path.join(a.out, name + ".pth"))
with open(os.path.join(a.out, name + ".done"), "w") as f:
    json.dump({"config": a.config, "seed": a.seed, "epochs": a.epochs, "test_acc": acc,
               "minutes": round((time.time() - t0) / 60, 1)}, f)
print(f"{name}: final test acc {acc:.2f}% in {(time.time() - t0) / 60:.1f} min", flush=True)
