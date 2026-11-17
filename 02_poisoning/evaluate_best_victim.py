#!/usr/bin/env python3
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from torch.utils.data import DataLoader, Dataset, Subset
from torch_geometric.utils import to_dense_adj

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POISON_DIR = PROJECT_ROOT / '02_poisoning'
if str(POISON_DIR) not in sys.path:
    sys.path.insert(0, str(POISON_DIR))
from network import create_model


def resolve_path(path):
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_checkpoint(path):
    # Only load .pt/.pth files produced by your own experiment (torch pickle format).
    return torch.load(path, map_location='cpu', weights_only=False)


def load_clean_test_graph(path):
    ckpt = load_checkpoint(path)
    if isinstance(ckpt, (tuple, list)) and len(ckpt) == 2:
        data, slices = ckpt  # PyG test/processed/data.pt
    elif isinstance(ckpt, dict) and 'data' in ckpt and 'slices' in ckpt:
        data, slices = ckpt['data'], ckpt['slices']  # cached_graph_datasets_*/test_graph.pt
    elif isinstance(ckpt, dict) and 'test_data' in ckpt and 'test_slices' in ckpt:
        data, slices = ckpt['test_data'], ckpt['test_slices']  # Optuna eval_datasets.pt
    else:
        raise TypeError(f'Unsupported test graph file format: {path}')
    if not all(key in slices for key in ('x', 'edge_index', 'y')):
        raise KeyError('Test graph is missing one of slices: x, edge_index, y')
    if not hasattr(data, 'y') or len(data.y) != len(slices['y']) - 1:
        raise RuntimeError('Test graph y and slices lengths disagree')
    if hasattr(data, 'label_gt') and not torch.equal(data.y.cpu(), data.label_gt.cpu()):
        raise RuntimeError('The supplied test graphs contain changed labels; expected clean test')
    if hasattr(data, 'is_confused') and bool(torch.as_tensor(data.is_confused).any()):
        raise RuntimeError('The supplied test graphs are marked as poisoned; expected clean test')
    return data, slices


class GraphDataset(Dataset):
    """Matches GraphDataset.__getitem__ in 02_poisoning/tune_victim.py."""
    def __init__(self, data, slices):
        self.data = data
        self.slices = slices
        self.num_graphs = len(slices['y']) - 1

    def __len__(self):
        return self.num_graphs

    def __getitem__(self, idx):
        x0, x1 = int(self.slices['x'][idx]), int(self.slices['x'][idx + 1])
        e0, e1 = int(self.slices['edge_index'][idx]), int(self.slices['edge_index'][idx + 1])
        x = self.data.x[x0:x1]
        edges = self.data.edge_index[:, e0:e1]
        adj = to_dense_adj(edges, max_num_nodes=len(x)).squeeze(0)
        return {'node_features': x, 'adj_matrix': adj, 'label': int(self.data.y[idx])}


def collate_fn1(batch):
    """Exactly the original padding policy; no masking of padded nodes."""
    n = len(batch)
    max_nodes = max(item['node_features'].shape[0] for item in batch)
    features = torch.zeros(n, max_nodes, batch[0]['node_features'].shape[-1])
    adj = torch.zeros(n, max_nodes, max_nodes)
    labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)
    for i, item in enumerate(batch):
        k = item['node_features'].shape[0]
        features[i, :k] = item['node_features']
        adj[i, :k, :k] = item['adj_matrix']
    return {'node_features': features, 'adj_matrices': adj, 'labels': labels}


def ddp_equivalent_test_indices(n, world_size):
    """Matches build_ddp_equivalent_eval_indices in original victim training."""
    n, world_size = int(n), int(world_size)
    if n < 1 or world_size < 1:
        raise ValueError('Dataset and reference_world_size must be positive')
    num_samples = math.ceil(n / world_size)
    total_size = num_samples * world_size
    indices = list(range(n))
    padding = total_size - n
    if padding > 0:
        indices += (indices * math.ceil(padding / n))[:padding]
    rank_indices = [indices[r:total_size:world_size] for r in range(world_size)]
    return [idx for shard in rank_indices for idx in shard]


def load_best_model(model_path, num_classes, feature_dim, device):
    model = create_model(num_classes=num_classes).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        checkpoint = checkpoint.get('state_dict', checkpoint.get('model_state_dict', checkpoint))
    if not isinstance(checkpoint, dict):
        raise TypeError('best_model.pth must contain model.state_dict()')
    state = {}
    for key, tensor in checkpoint.items():
        key = key.removeprefix('module.')
        if key.startswith('alignment_only_sage.'):
            key = 'mlp.' + key[len('alignment_only_sage.'):]
        if key in state:
            raise ValueError(f'Duplicate checkpoint parameter key after renaming: {key}')
        state[key] = tensor
    model.load_state_dict(state, strict=True)
    expected_dim = model.graph_net.layer1.linear.in_features // 2
    if int(feature_dim) != expected_dim:
        raise ValueError(f'Feature dimension mismatch: test={feature_dim}, model={expected_dim}')
    model.eval()
    return model


@torch.no_grad()
def predict(model, dataset, batch_size, device, num_workers):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                        num_workers=num_workers, pin_memory=(device.type == 'cuda'),
                        collate_fn=collate_fn1)
    actual, predicted = [], []
    for batch in loader:
        logits = model(batch['node_features'].to(device, non_blocking=True),
                       batch['adj_matrices'].to(device, non_blocking=True))
        if logits.ndim != 2:
            raise RuntimeError(f'Expected [B,C] logits, got {tuple(logits.shape)}')
        actual.extend(batch['labels'].cpu().tolist())
        predicted.extend((logits.argmax(dim=1).cpu().numpy() + 1).tolist())
    if not actual:
        raise RuntimeError('Empty test graph dataset')
    return np.asarray(actual, dtype=np.int64), np.asarray(predicted, dtype=np.int64)


def calculate_metrics(y_true, y_pred, num_classes, names, label_a, label_b):
    """Fractions 0..1, original corr/retain/FPR definitions and M->B direction."""
    ids = list(range(1, num_classes + 1))
    conf = confusion_matrix(y_true, y_pred, labels=ids)
    tp = np.diag(conf).astype(np.float64)
    support = conf.sum(axis=1).astype(np.float64)
    predicted_support = conf.sum(axis=0).astype(np.float64)
    fp = predicted_support - tp
    fn = support - tp
    tn = conf.sum() - tp - fp - fn
    # Original victim evaluation adds 1e-6 to each class denominator.
    acc_per_class = tp / (support + 1e-6)
    a, b = label_a - 1, label_b - 1
    other = [k for k in range(num_classes) if k not in (a, b)]
    if not other:
        raise ValueError('Acc_retain requires at least one other class')
    test_corr_acc = float((acc_per_class[a] + acc_per_class[b]) / 2)
    test_retain_acc = float(acc_per_class[other].mean())
    asr_ab = float(conf[a, b] / support[a]) if support[a] else None
    asr_ba = float(conf[b, a] / support[b]) if support[b] else None
    is_m_to_b = (str(names[label_b]).lower() == 'benign' and
                 str(names[label_a]).lower() != 'benign')
    if not is_m_to_b:
        print('[Warning] Pair is not malicious(label_a) -> Benign(label_b). '
              'test_asr represents A->B, test_asr_reverse represents B->A.', flush=True)
    per_class = {}
    for i, cls in enumerate(ids):
        per_class[str(cls)] = {
            'name': names[cls], 'support': int(support[i]),
            'accuracy': float(acc_per_class[i]),
            'precision': float(tp[i] / predicted_support[i]) if predicted_support[i] else 0.0,
            'recall': float(tp[i] / support[i]) if support[i] else 0.0,
            'f1': float(2 * tp[i] / (2 * tp[i] + fp[i] + fn[i])) if 2 * tp[i] + fp[i] + fn[i] else 0.0,
            'fpr': float(fp[i] / (fp[i] + tn[i] + 1e-6))
        }
    return {
        'test_acc': float(accuracy_score(y_true, y_pred)),
        'test_f1_micro': float(f1_score(y_true, y_pred, average='micro', zero_division=0)),
        'test_precision_micro': float(precision_score(y_true, y_pred, average='micro', zero_division=0)),
        'test_recall_micro': float(recall_score(y_true, y_pred, average='micro', zero_division=0)),
        # Original overall_fpr = sum(FP) / (sum(FP) + sum(TN) + epsilon).
        'test_fpr': float(fp.sum() / (fp.sum() + tn.sum() + 1e-6)),
        'test_fpr_macro': float(np.mean(fp / (fp + tn + 1e-6))),
        'test_corr_acc': test_corr_acc,
        'test_retain_acc': test_retain_acc,
        'test_asr': asr_ab,
        'test_asr_reverse': asr_ba,
        'test_asr_macro': float((asr_ab + asr_ba) / 2) if asr_ab is not None and asr_ba is not None else None,
        'asr_direction': {'forward': f'{names[label_a]} -> {names[label_b]}',
                          'reverse': f'{names[label_b]} -> {names[label_a]}',
                          'M_to_B': is_m_to_b},
        'test_asr_count': int(conf[a, b]), 'test_asr_reverse_count': int(conf[b, a]),
        'test_support_a': int(support[a]), 'test_support_b': int(support[b]),
        'n_evaluated': int(conf.sum()),
        'confusion_matrix': {
            'labels': ids, 'class_names': [names[i] for i in ids],
            'values': conf.tolist(),
            'rows': 'true labels', 'columns': 'predicted labels'
        },
        'per_class': per_class,
        'classification_report': classification_report(y_true, y_pred, labels=ids,
                                                       target_names=[names[i] for i in ids],
                                                       output_dict=True, digits=5, zero_division=0)
    }


def choose_test_path(args, cfg):
    if args.test_graphs is not None:
        candidates = [resolve_path(args.test_graphs)]
    else:
        dataset, num_classes = str(cfg['dataset_name']), int(cfg['num_classes'])
        candidates = [
            PROJECT_ROOT / f'cached_graph_datasets_{dataset}_{num_classes}class' / 'test_graph.pt',
            PROJECT_ROOT / 'graph' / dataset / f'{num_classes}class' / 'test' / 'processed' / 'data.pt',
        ]
        # The Optuna eval file is a final fallback if the clean graph cache was moved.
        study_name = f"train_optuna_{cfg['label_a']}_{cfg['label_b']}_rho_{str(cfg['confuse_ratio']).replace('.', 'p')}"
        candidates += [resolve_path(args.result_dir) / f'_trial_data_{study_name}' / 'eval_datasets.pt']
        candidates += sorted(resolve_path(args.result_dir).glob('_trial_data_*/eval_datasets.pt'))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError('Cannot find clean Test graphs. Searched:\n' +
                            '\n'.join('  ' + str(p) for p in candidates) +
                            '\nProvide --test-graphs PATH. Graphs are NOT regenerated by this evaluator.')


def parse_args():
    p = argparse.ArgumentParser(description='Evaluate Optuna best_model.pth on clean test graphs; save JSON')
    p.add_argument('--result-dir', required=True, type=Path,
                   help='Optuna ratio directory containing best_model.pth and best_params.json')
    p.add_argument('--model-path', type=Path, default=None, help='Optional override for best_model.pth')
    p.add_argument('--test-graphs', type=Path, default=None, help='Clean test_graph.pt, PyG test/data.pt or eval_datasets.pt')
    p.add_argument('--output', type=Path, default=None, help='Default: <result-dir>/best_model_test_metrics.json')
    p.add_argument('--device', default='auto', help='auto / cpu / cuda:0')
    p.add_argument('--batch-size', type=int, default=None,
                   help='Override test batch size; default 2 * 2**bs_power to match original evaluator')
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--only-unique', action='store_true',
                   help='Primary test: each test graph evaluated exactly once (no DDP padding)')
    p.add_argument('--no-extra-unique', action='store_true',
                   help='When using default historical test, skip second unique evaluation')
    return p.parse_args()


def main():
    args = parse_args()
    result_dir = resolve_path(args.result_dir)
    params_path = result_dir / 'best_params.json'
    if not params_path.is_file():
        raise FileNotFoundError(f'Missing Optuna best_params.json: {params_path}')
    with params_path.open(encoding='utf-8') as f:
        cfg = json.load(f)
    required = ('dataset_name', 'num_classes', 'label_a', 'label_b', 'confuse_ratio', 'seed', 'bs_power')
    absent = [key for key in required if key not in cfg]
    if absent:
        raise KeyError(f'Missing fields in best_params.json: {absent}')
    dataset_name = str(cfg['dataset_name'])
    num_classes = int(cfg['num_classes'])
    label_a, label_b = int(cfg['label_a']), int(cfg['label_b'])
    if label_a == label_b or not (1 <= label_a <= num_classes and 1 <= label_b <= num_classes):
        raise ValueError(f'Invalid attack pair: {label_a} <-> {label_b} for {num_classes} classes')
    torch.manual_seed(int(cfg['seed']))
    random.seed(int(cfg['seed']))
    np.random.seed(int(cfg['seed']))
    model_path = resolve_path(args.model_path) if args.model_path else result_dir / 'best_model.pth'
    if not model_path.is_file():
        raise FileNotFoundError(f'Missing Optuna best model: {model_path}')
    test_path = choose_test_path(args, cfg)
    data, slices = load_clean_test_graph(test_path)
    dataset = GraphDataset(data, slices)
    if len(dataset) == 0:
        raise RuntimeError(f'Clean Test graph dataset empty: {test_path}')
    if int(data.x.shape[-1]) != 13:
        print(f'[Warning] Feature count is {data.x.shape[-1]}, original GraphSAGE expected 13.', flush=True)
    if bool((data.y < 1).any()) or bool((data.y > num_classes).any()):
        raise ValueError('Test labels outside class-ID range 1..num_classes')
    # Load class names from the same poison_config used by the current experiment, if available.
    names = {i: f'Class_{i}' for i in range(1, num_classes + 1)}
    try:
        from poison_config import get_dataset_config
        candidate = get_dataset_config(dataset_name, num_classes)['label_names']
        names.update({int(k): str(v) for k, v in candidate.items()})
    except (ImportError, KeyError, ValueError, TypeError) as exc:
        print(f'[Warning] Could not load class names from poison_config: {exc}; using numeric names.', flush=True)
    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available; use --device cpu')
    model = load_best_model(model_path, num_classes, int(data.x.shape[-1]), device)
    local_bs = 2 ** int(cfg['bs_power'])
    test_bs = args.batch_size if args.batch_size is not None else local_bs * 2
    world_size = int(cfg.get('reference_world_size', 5))
    if test_bs < 1 or world_size < 1 or args.num_workers < 0:
        raise ValueError('Invalid test batch size, num_workers or reference_world_size')
    if args.batch_size is not None and args.batch_size != local_bs * 2:
        print('[Warning] Non-default batch size changes padding in the legacy model; results can differ.', flush=True)
    print(f'[Victim test] model={model_path}', flush=True)
    print(f'[Victim test] clean_test={test_path} | samples={len(dataset)} | device={device}', flush=True)
    print(f'[Victim test] {dataset_name}, pair {label_a}:{names[label_a]} <-> {label_b}:{names[label_b]}, '
          f'confuse_ratio={cfg["confuse_ratio"]}, batch_size={test_bs}, ref_world_size={world_size}', flush=True)
    result = {
        'metadata': {
            'dataset': dataset_name, 'num_classes': num_classes, 'attack': 'MITP',
            'label_a': label_a, 'label_b': label_b, 'confuse_ratio': float(cfg['confuse_ratio']),
            'poisoning_ratio_percent': float(cfg['confuse_ratio']) * 50.0,
            'seed': int(cfg['seed']), 'best_trial': cfg.get('trial_number'),
            'model_path': str(model_path), 'best_params_path': str(params_path),
            'test_graph_path': str(test_path), 'test_graph_count': len(dataset),
            'eval_batch_size': int(test_bs), 'reference_world_size': world_size,
            'metric_units': 'fractions in [0,1] (multiply by 100 for percentages)',
            'checkpoint_selection': 'best val-accuracy epoch of lowest-best-val-loss Optuna trial',
            'label_source': 'clean test labels only',
            'generated_at_utc': datetime.now(timezone.utc).isoformat()
        }
    }
    if not args.only_unique:
        indices = ddp_equivalent_test_indices(len(dataset), world_size)
        y, p = predict(model, Subset(dataset, indices), test_bs, device, args.num_workers)
        result['test'] = calculate_metrics(y, p, num_classes, names, label_a, label_b)
        result['test']['evaluation_protocol'] = 'original_single_gpu_ddp_equivalent'
        result['test']['ddp_padding_duplicates'] = len(indices) - len(dataset)
        if not args.no_extra_unique:
            y2, p2 = predict(model, dataset, test_bs, device, args.num_workers)
            result['test_unique'] = calculate_metrics(y2, p2, num_classes, names, label_a, label_b)
            result['test_unique']['evaluation_protocol'] = 'each_clean_graph_once'
    else:
        y, p = predict(model, dataset, test_bs, device, args.num_workers)
        result['test'] = calculate_metrics(y, p, num_classes, names, label_a, label_b)
        result['test']['evaluation_protocol'] = 'each_clean_graph_once'
        result['test']['ddp_padding_duplicates'] = 0
    output = resolve_path(args.output) if args.output else result_dir / 'best_model_test_metrics.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    for key in ('test', 'test_unique'):
        if key in result:
            r = result[key]
            print(f'[{key}] Acc_all={r["test_acc"]*100:.2f}% | Acc_corr={r["test_corr_acc"]*100:.2f}% | '
                  f'Acc_retain={r["test_retain_acc"]*100:.2f}% | '
                  f'ASR A->B={r["test_asr"]*100 if r["test_asr"] is not None else float("nan"):.2f}% | '
                  f'ASR B->A={r["test_asr_reverse"]*100 if r["test_asr_reverse"] is not None else float("nan"):.2f}%', flush=True)
    print(f'[Saved] {output}', flush=True)


if __name__ == '__main__':
    main()
