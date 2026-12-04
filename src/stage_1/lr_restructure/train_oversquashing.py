import argparse
import csv
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from utils.se3_utils import RadialNetwork
from stage_1.experiments.neurreps.oversquashing.synthetic_dataset import (
    GraphTransferDataset, GeometricGraphTransferDataset, graph_transfer_collate_fn,
)
from stage_1.experiments.neurreps.oversquashing.metrics import (
    EmbeddingCapture, jacobian_sensitivity, mi_lower_bound,
)
from stage_1.lr_restructure.oversquashing_classifier import LRRestructureClassifier
from stage_1.lr_restructure.seeds import realization_seeds

BASELINES = ("dimenet", "nequip_allegro")
CONTROLS = ("mean_pool", "attn_pool")


def _avg_num_neighbors(positions: torch.Tensor, cutoff: float) -> float:
    dist = torch.cdist(positions, positions)
    n = positions.shape[0]
    within_cutoff = (dist <= cutoff) & ~torch.eye(n, dtype=torch.bool, device=positions.device)
    return max(1.0, float(within_cutoff.sum(dim=-1).float().mean().item()))


def build_dataset(task, topology, r, classes, samples, seed, cutoff, class_spacing, max_retries=20):
    if task != "geometric":
        return GraphTransferDataset(topology, r, classes, samples, seed=seed, cutoff=cutoff)
    last_err = None
    for attempt in range(max_retries):
        try:
            return GeometricGraphTransferDataset(
                topology, r, classes, samples, seed=seed + attempt, cutoff=cutoff,
                class_spacing=class_spacing,
            )
        except RuntimeError as e:
            last_err = e
    raise last_err


def build_model(variant: str, dataset, config: dict):
    if variant == "dimenet":
        from stage_1.experiments.neurreps.oversquashing.dimenet_baseline import DimeNetPlusPlusClassifier
        num_layers = max(1, dataset.realized_r + config["baseline_layer_margin"])
        return DimeNetPlusPlusClassifier(
            num_node_types=dataset.num_atom_types, classes=config["classes"], num_layers=num_layers,
            cutoff=config["cutoff"],
        )
    if variant == "nequip_allegro":
        from stage_1.experiments.neurreps.oversquashing.nequip_allegro_baseline import NequIPAllegroClassifier
        num_layers = max(1, dataset.realized_r + config["baseline_layer_margin"])
        avg_num_neighbors = _avg_num_neighbors(dataset.positions, config["cutoff"])
        return NequIPAllegroClassifier(
            num_node_types=dataset.num_atom_types, classes=config["classes"], num_layers=num_layers,
            cutoff=config["cutoff"], avg_num_neighbors=avg_num_neighbors,
        )
    if variant in CONTROLS:
        from stage_1.experiments.neurreps.oversquashing.trivial_pool_classifier import TrivialPoolClassifier
        return TrivialPoolClassifier(
            num_atom_types=dataset.num_atom_types, classes=config["classes"], embed_dim=config["feature_dim"],
            hidden_dim=config["hidden_dim"], pool="mean" if variant == "mean_pool" else "attn",
        )
    return LRRestructureClassifier(
        radial_net=RadialNetwork, num_atom_types=dataset.num_atom_types, max_degree=2,
        num_layers=config["num_layers"], feature_dim=config["feature_dim"],
        hidden_dim=config["hidden_dim"], edge_cutoff=config["cutoff"], n_max=1,
        classes=config["classes"], n_master_nodes=config["num_master_nodes"],
    )


def _to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return out


def call_model(model, variant: str, batch: dict, device: torch.device):
    batch = _to_device(batch, device)
    if variant in BASELINES:
        return model(batch["x"], batch["types"], batch["mask"], batch["target_idx"], edge_feats=batch["edge_feats"])
    if variant in CONTROLS:
        return model(
            batch["x"], batch["types"], batch["masses"], batch["mask"], batch["V"],
            batch["mol_props"], batch["edge_feats"], batch["target_idx"],
        )
    return model(
        batch["x"], batch["types"], batch["masses"], batch["mask"], batch["V"],
        batch["mol_props"], batch["edge_feats"], batch["target_idx"],
        seed_masses=batch["seed_masses"],
    )


def train_one(topology, r, variant, config: dict, device: torch.device) -> dict:
    seed = config["seed"]
    weight_seed = config.get("weight_seed")
    torch.manual_seed(seed if weight_seed is None else weight_seed)
    dataset = build_dataset(
        config["task"], topology, r, config["classes"], config["samples_per_config"], seed,
        config["cutoff"], config["geometric_class_spacing"],
    )
    label_idx = dataset.label_idx
    classes = config["classes"]
    n_val = max(1, int(len(dataset) * config["val_fraction"]))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        train_set, batch_size=config["batch_size"], shuffle=True, collate_fn=graph_transfer_collate_fn,
    )
    val_loader = DataLoader(
        val_set, batch_size=config["batch_size"], shuffle=False, collate_fn=graph_transfer_collate_fn,
    )

    model = build_model(variant, dataset, config).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"], fused=(device.type == "cuda"))

    train_model = model
    if config.get("torch_compile") and variant not in BASELINES + CONTROLS:
        torch._dynamo.config.capture_dynamic_output_shape_ops = True
        compile_mode = config.get("compile_mode")
        if compile_mode == "reduce-overhead":
            train_model = torch.compile(model, mode=compile_mode)
        else:
            train_model = torch.compile(model, dynamic=True, **({"mode": compile_mode} if compile_mode else {}))

    loss = None
    for epoch in range(config["epochs"]):
        model.train()
        for batch in train_loader:
            opt.zero_grad()
            logits = call_model(train_model, variant, batch, device)
            loss = F.cross_entropy(logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_grad_norm"])
            opt.step()
        if config["log_every"] and epoch % config["log_every"] == 0 and loss is not None:
            print(f"[{variant} {topology} r={r}] epoch={epoch} loss={loss.item():.4f}", flush=True)

    model.eval()
    embedding_module = model.input_embedding_module
    total_ce, correct, total = 0.0, 0, 0
    sens_values = []
    for batch in val_loader:
        batch_dev = _to_device(batch, device)
        B = batch_dev["labels"].shape[0]
        label_idx_t = torch.full((B,), label_idx, dtype=torch.long, device=device)
        with EmbeddingCapture(embedding_module) as cap:
            logits = call_model(model, variant, batch, device)
            sens_values.append(jacobian_sensitivity(logits, cap.captured, label_idx_t))
        logits_d = logits.detach()
        total_ce += F.cross_entropy(logits_d, batch_dev["labels"], reduction="sum").item()
        correct += (logits_d.argmax(dim=-1) == batch_dev["labels"]).sum().item()
        total += B

    val_ce = total_ce / max(1, total)
    return {
        "val_error": 1.0 - correct / max(total, 1),
        "jacobian_sensitivity": sum(sens_values) / max(1, len(sens_values)),
        "mi_lower_bound": mi_lower_bound(classes, val_ce),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=str, default="geometric", choices=["type", "geometric"])
    parser.add_argument("--topologies", type=str, nargs="+", default=["chain"])
    parser.add_argument("--r-values", type=int, nargs="+", default=[2, 6, 8])
    parser.add_argument("--variants", type=str, nargs="+", default=["eqfsa"],choices=["eqfsa", *BASELINES, *CONTROLS])
    parser.add_argument("--baseline-layer-margin", type=int, default=4)
    parser.add_argument("--classes", type=int, default=5)
    parser.add_argument("--samples-per-config", type=int, default=240)
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--geometric-class-spacing", type=float, default=None)
    parser.add_argument("--feature-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-master-nodes", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--num-realizations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--weight-seeds", type=int, nargs="+", default=None)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--outdir", type=str, default="stage_1/lr_restructure/results_oversquashing")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--torch-compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-mode", type=str, default="reduce-overhead",choices=[None, "default", "reduce-overhead", "max-autotune"],)
    args = parser.parse_args()

    if args.smoke_test:
        args.r_values = [6] if args.task == "geometric" else [2]
        args.epochs = 2
        args.samples_per_config = 10
        args.topologies = args.topologies[:1]
        args.num_realizations = 1
        args.batch_size = 4
        args.feature_dim = 8
        args.hidden_dim = 16
        args.num_layers = 2
        args.num_master_nodes = 2

    device = torch.device(args.device) if args.device else (
        torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    )
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    os.makedirs(args.outdir, exist_ok=True)
    csv_path = os.path.join(args.outdir, "results.csv")

    with open(csv_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow([
            "variant", "topology", "r", "realization", "seed", "weight_seed",
            "val_error", "jacobian_sensitivity", "mi_lower_bound",
        ])
        seeds = realization_seeds(args.seed, args.num_realizations, args.seeds)
        if args.weight_seeds:
            assert len(args.weight_seeds) == len(seeds), (
                f"--weight-seeds ({len(args.weight_seeds)}) must match the number of data seeds "
                f"({len(seeds)}) -- one weight-init seed per realization."
            )
            weight_seeds = list(args.weight_seeds)
        else:
            weight_seeds = [None] * len(seeds)
        for variant in args.variants:
            for topology in args.topologies:
                for r in args.r_values:
                    for real, (seed, weight_seed) in enumerate(zip(seeds, weight_seeds)):
                        config = dict(vars(args))
                        config["seed"] = seed
                        config["weight_seed"] = weight_seed
                        logged_weight_seed = seed if weight_seed is None else weight_seed
                        try:
                            result = train_one(topology, r, variant, config, device)
                        except RuntimeError as e:
                            writer.writerow([
                                variant, topology, r, real, seed, logged_weight_seed,
                                "skipped", "skipped", "skipped",
                            ])
                            fcsv.flush()
                            print(
                                f"variant={variant} {topology} r={r} realization={real} seed={seed} "
                                f"weight_seed={logged_weight_seed} SKIPPED: {e}",
                                flush=True,
                            )
                            continue
                        writer.writerow([
                            variant, topology, r, real, seed, logged_weight_seed,
                            result["val_error"], result["jacobian_sensitivity"], result["mi_lower_bound"],
                        ])
                        fcsv.flush()
                        print(
                            f"variant={variant} {topology} r={r} realization={real} seed={seed} "
                            f"weight_seed={logged_weight_seed} val_error={result['val_error']:.4f} "
                            f"jacobian={result['jacobian_sensitivity']:.4g} "
                            f"mi={result['mi_lower_bound']:.4f}",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
