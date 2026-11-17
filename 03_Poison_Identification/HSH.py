

#!/usr/bin/env python3
"""Standalone Layer1 HSH identification using a frozen Optuna MITP victim.

Supports the Optuna best_model.pth, retained poisoned graph bundles, or exact
MITP regeneration from already-built clean graph caches. Does not retrain,
reconstruct burst graphs, or change HSH/manual-audit inference.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
MODULE_DIR = ROOT / '02_poisoning'

if MODULE_DIR.is_dir() and str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

LAYER_NAMES = {
    'graphsage_layer1': 'GraphSAGE Layer 1',
    'graphsage_layer2': 'GraphSAGE Layer 2',
    'mlp_features': 'MLP',
    'classifier_logits': 'Classifier Logits',
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def read_graph_bundle(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f'Missing graph bundle: {path}')
    return torch.load(path, map_location='cpu', weights_only=False)


def _load_json(path):
    with Path(path).open('r', encoding='utf-8') as f:
        return json.load(f)


def _path(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def _ratio_tag(ratio):
    return f'{float(ratio):.2f}'.replace('.', 'p')


def _find_optuna_dir(ratio, dataset=None, num_classes=None, explicit_dir=None, model_path=None):
    if explicit_dir is not None:
        directory = _path(explicit_dir)
        if not (directory / 'best_params.json').is_file():
            raise FileNotFoundError(f'Optuna best_params.json missing in: {directory}')
        return directory
    if model_path is not None:
        parent = _path(model_path).parent
        if (parent / 'best_params.json').is_file():
            return parent
    # Do not silently guess a pair if several Optuna experiments match.
    base = ROOT / 'optuna_results'
    candidates = sorted(p.parent for p in base.glob('*/[0-9]*class/*/rho_*/best_params.json')
                        if p.parent.name in (f'rho_{_ratio_tag(ratio)}',
                                             f"rho_{str(float(ratio)).replace('.', 'p')}")
                        and (dataset is None or p.parent.parents[2].name == dataset)
                        and (num_classes is None or p.parent.parents[1].name == f'{num_classes}class'))
    if len(candidates) > 1:
        raise RuntimeError('More than one matching Optuna experiment; pass --optuna-dir: '
                           + ', '.join(str(p) for p in candidates))
    return candidates[0] if candidates else None


def _check_optuna_metadata(info, dataset, num_classes, ratio):
    required = ('dataset_name', 'num_classes', 'label_a', 'label_b', 'confuse_ratio', 'seed')
    missing = [key for key in required if key not in info]
    if missing:
        raise RuntimeError(f'Optuna best_params.json is missing: {missing}')
    if dataset is not None and info['dataset_name'] != dataset:
        raise RuntimeError(f'Dataset mismatch: {dataset} vs {info["dataset_name"]}')
    if num_classes is not None and int(info['num_classes']) != int(num_classes):
        raise RuntimeError(f'Class count mismatch: {num_classes} vs {info["num_classes"]}')
    if abs(float(info['confuse_ratio']) - float(ratio)) > 1e-9:
        raise RuntimeError(f'Poison ratio mismatch: {ratio} vs {info["confuse_ratio"]}')
    if int(info['label_a']) == int(info['label_b']):
        raise RuntimeError('Invalid identical class labels in Optuna metadata')


def _clean_cache_sources(dataset, num_classes, seed, poison_validation, input_csv):
    """Read clean, preconstructed graphs; never run GraphMitDataset.process()."""
    cache = ROOT / f'cached_graph_datasets_{dataset}_{num_classes}class'
    graph_roots = [ROOT / 'graph' / dataset / f'{num_classes}class',
                   ROOT / 'graph' / dataset / f'{num_classes}class']
    exported = all((cache / f).is_file() for f in ('trainval_graph.pt', 'trainval_split.pt', 'test_graph.pt'))
    if exported:
        meta = cache / 'graph_cache_meta.json'
        if meta.is_file():
            old = _load_json(meta)
            for key, expected in [('dataset_name', dataset), ('num_classes', num_classes),
                                  ('seed', seed), ('poison_validation', poison_validation)]:
                if key in old and old[key] != expected:
                    raise RuntimeError(f'Clean graph cache metadata mismatch for {key}: '
                                       f'{old[key]} != {expected}. Rebuild the correct graph cache first.')
            if input_csv is not None and old.get('input_csv'):
                saved_source = Path(old['input_csv'])
                requested_source = _path(input_csv)
                if saved_source.name != requested_source.name:
                    raise RuntimeError(f'Clean graph cache CSV mismatch: {saved_source.name} vs '
                                       f'{requested_source.name}')
        else:
            print('[HSH] Warning: exported clean graph cache has no metadata; source cannot be fully verified.')
        return (read_graph_bundle(cache / 'trainval_graph.pt'),
                _load_split(cache / 'trainval_split.pt'),
                read_graph_bundle(cache / 'test_graph.pt'), cache)
    for graph_root in graph_roots:
        trainval_file = graph_root / 'trainval' / 'processed' / 'data.pt'
        test_file = graph_root / 'test' / 'processed' / 'data.pt'
        if not (trainval_file.is_file() and test_file.is_file()):
            continue
        print(f'[HSH] Using existing PyG processed graphs: {graph_root}', flush=True)
        trainval = _read_pyg_graph(trainval_file)
        test = _read_pyg_graph(test_file)
        split_file = cache / 'trainval_split.pt'
        if split_file.is_file():
            split = _load_split(split_file)
        else:
            idx_file = graph_root / 'trainval' / 'processed' / 'valid_indices_valid.csv'
            if not idx_file.is_file():
                raise FileNotFoundError(f'Graph membership CSV missing: {idx_file}')
            csv_path = _path(input_csv) if input_csv is not None else None
            meta = cache / 'graph_cache_meta.json'
            if csv_path is None and meta.is_file():
                csv_path = Path(_load_json(meta)['input_csv'])
            if csv_path is None or not csv_path.is_file():
                raise FileNotFoundError('To reconstruct the original 8:1:1 membership from '
                                        'processed/data.pt, pass --input-csv with the exact tuning CSV')
            from sklearn.model_selection import train_test_split
            original = pd.read_csv(csv_path)
            df_train, df_temp = train_test_split(original, test_size=0.2,
                                                 random_state=seed, stratify=original['label'])
            df_valid, _ = train_test_split(df_temp, test_size=0.5,
                                            random_state=seed, stratify=df_temp['label'])
            train_rows, valid_rows = set(df_train.index), set(df_valid.index)
            graph_rows = pd.read_csv(idx_file)['valid_indices'].tolist()
            if len(graph_rows) != len(trainval['slices']['y']) - 1:
                raise RuntimeError('Existing PyG graph and original-row index counts do not match')
            train_indices, valid_indices = [], []
            for i, row in enumerate(graph_rows):
                if row in train_rows:
                    train_indices.append(i)
                elif row in valid_rows:
                    valid_indices.append(i)
                else:
                    raise RuntimeError(f'Original train/validation graph membership unknown: {row}')
            split = {'train_indices': train_indices, 'valid_indices': valid_indices}
        return trainval, split, test, graph_root
    raise FileNotFoundError(f'No usable clean TrainVal/Test graph cache for {dataset}/{num_classes}class. '
                            f'Expected {cache}/trainval_graph.pt or graph/.../trainval/processed/data.pt')


def _read_pyg_graph(path):
    obj = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(obj, dict) and 'data' in obj and 'slices' in obj:
        return obj
    if isinstance(obj, (tuple, list)) and len(obj) == 2:
        return {'data': obj[0], 'slices': obj[1]}
    raise TypeError(f'Unexpected processed graph format: {path}')


def _load_split(path):
    info = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(info, dict) or not all(k in info for k in ('train_indices', 'valid_indices')):
        raise RuntimeError(f'Invalid TrainVal membership map: {path}')
    return info


def _regenerate_optuna_poisoned_graphs(optuna_dir, info, input_csv=None):
    """Reapply the SAME tune_victim.MITP implementation on cached clean graphs."""
    dataset = str(info['dataset_name'])
    num_classes, seed = int(info['num_classes']), int(info['seed'])
    a, b = int(info['label_a']), int(info['label_b'])
    ratio = float(info['confuse_ratio'])
    fix_ratio = float(info.get('fix_ratio', 0.0))
    poison_validation = bool(info.get('poison_validation', True))
    if not poison_validation:
        raise RuntimeError('Automatic regeneration currently requires poison_validation=True. '
                           'Use the original Optuna --keep_trial_data bundles for other modes.')
    trainval, split, test, source = _clean_cache_sources(dataset, num_classes, seed,
                                                         poison_validation, input_csv)
    # Import the exact selection/subsetting code that was used for tuning.
    try:
        from tune_victim import GraphDataConfuser
    except ImportError as exc:
        raise ImportError('Regeneration requires the original 02_poisoning/tune_victim.py '
                          'and its Python dependencies; no replacement poisoning algorithm was used.') from exc
    class GraphWrapper:
        def __init__(self, data, slices):
            self._data, self.slices = data, slices
    label_names = load_label_names(dataset, num_classes)
    confuser = GraphDataConfuser(GraphWrapper(trainval['data'], trainval['slices']), a, b,
                                  label_names, ratio, fix_ratio, seed)
    confuser.confuse_and_fix()
    train_indices, valid_indices = list(split['train_indices']), list(split['valid_indices'])
    graph_count = len(trainval['slices']['y']) - 1
    if len(train_indices) + len(valid_indices) != graph_count or \
       len(set(train_indices).intersection(valid_indices)) or \
       len(set(train_indices + valid_indices)) != graph_count:
        raise RuntimeError('TrainVal membership is inconsistent with the cached graph count')
    valid_data, valid_slices = confuser.create_subset_data_slices(valid_indices)
    subsets = confuser.get_subset_indices()
    keep_train = set(train_indices)
    train_bundle = {}
    for name in ('all_confused', 'unfixed', 'clean', 'fixed_only'):
        indices = [idx for idx in subsets[name] if idx in keep_train]
        if not indices:
            continue
        data, slices = confuser.create_subset_data_slices(indices)
        train_bundle[name] = {'data': data, 'slices': slices, 'indices': indices}
    if 'all_confused' not in train_bundle:
        raise RuntimeError('No training graphs after regenerating MITP')
    eval_bundle = {'valid_data': valid_data, 'valid_slices': valid_slices,
                   'test_data': test['data'], 'test_slices': test['slices']}
    target = optuna_dir / 'poisoned_graphs'
    target.mkdir(parents=True, exist_ok=True)
    train_path, eval_path = target / 'train_subsets.pt', target / 'eval_datasets.pt'
    # A manifest is written last, so partial writes are not mistaken for valid output.
    for path, obj in ((train_path, train_bundle), (eval_path, eval_bundle)):
        temporary = path.with_suffix('.pt.tmp')
        torch.save(obj, temporary, _use_new_zipfile_serialization=True)
        temporary.replace(path)
    manifest = {'source': 'regenerated_using_tune_victim.GraphDataConfuser',
                'clean_graphs': str(source), 'dataset_name': dataset,
                'num_classes': num_classes, 'seed': seed, 'confuse_ratio': ratio,
                'label_a': a, 'label_b': b, 'fix_ratio': fix_ratio,
                'poison_validation': poison_validation,
                'note': 'Use only if these clean graphs are the SAME cache as the Optuna trial.'}
    (target / 'poison_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'[HSH] Regenerated original MITP poisoned bundles: {target}', flush=True)
    return train_path, eval_path


def load_label_names(dataset, num_classes):
    try:
        from poison_config import get_dataset_config
    except ModuleNotFoundError as exc:
        if exc.name != 'poison_config':
            raise
    else:
        return get_dataset_config(dataset, num_classes)['label_names']
    # GitHub Optuna does not require poison_config.py. Mirror its documented labels.
    presets = {
        ('CICIDS2018', 9): {1: 'Botnet', 2: 'BruteForce-SSH', 3: 'DDoS-HOIC',
                             4: 'DDoS-LOIC-HTTP', 5: 'DoS-GoldenEye', 6: 'DoS-Hulk',
                             7: 'DoS-SlowHTTPTest', 8: 'DoS-Slowloris', 9: 'Benign'},
        ('CICIDS2017', 8): {1: 'DoS-Hulk', 2: 'DoS-GoldenEye', 3: 'DoS-Slowloris',
                             4: 'DoS-SlowHTTPTest', 5: 'FTP-Patator', 6: 'SSH-Patator',
                             7: 'Web-Attack', 8: 'Benign'},
    }
    return presets.get((dataset, num_classes), {i: f'Class {i}' for i in range(1, num_classes + 1)})


def discover_artifacts(dataset, num_classes, attack, ratio, train_path=None, model_path=None,
                       eval_path=None, optuna_dir=None, input_csv=None, force_rebuild_poison=False):
    """Return model/train/eval paths and Optuna metadata (None in legacy mode)."""
    optuna_dir = _find_optuna_dir(ratio, dataset, num_classes, optuna_dir, model_path)
    if optuna_dir is not None:
        info = _load_json(optuna_dir / 'best_params.json')
        _check_optuna_metadata(info, dataset, num_classes, ratio)
        model = _path(model_path) if model_path else optuna_dir / 'best_model.pth'
        if not model.is_file():
            raise FileNotFoundError(f'Optuna victim model not found: {model}')
        if (train_path is None) != (eval_path is None):
            raise ValueError('When overriding Optuna poisoned data, pass BOTH '
                             '--train-graphs and --eval-graphs to avoid mixing graph sources')
        if force_rebuild_poison and train_path is not None:
            raise ValueError('--force-rebuild-poison cannot be combined with --train-graphs/--eval-graphs')
        if train_path is None:
            candidate_dirs = [optuna_dir / 'poisoned_graphs', optuna_dir]
            candidate_dirs.extend(sorted(p for p in optuna_dir.glob('_trial_data_*') if p.is_dir()))
            matches = [(d / 'train_subsets.pt', d / 'eval_datasets.pt') for d in candidate_dirs
                       if (d / 'train_subsets.pt').is_file() and (d / 'eval_datasets.pt').is_file()
                       and (d != optuna_dir / 'poisoned_graphs'
                            or (d / 'poison_manifest.json').is_file())]
            if force_rebuild_poison or not matches:
                if not force_rebuild_poison:
                    print('[HSH] Optuna discarded its trial bundles; reconstructing identical MITP '
                          'from already-built clean graph cache.', flush=True)
                resolved_train, resolved_eval = _regenerate_optuna_poisoned_graphs(
                    optuna_dir, info, input_csv=input_csv)
            else:
                resolved_train, resolved_eval = matches[0]
                print(f'[HSH] Reusing Optuna poisoned bundles: {resolved_train.parent}', flush=True)
            if train_path is None:
                train_path = resolved_train
            if eval_path is None:
                eval_path = resolved_eval
        train_path, eval_path = _path(train_path), _path(eval_path)
        for key, path in (('train-graphs', train_path), ('eval-graphs', eval_path)):
            if not path.is_file():
                raise FileNotFoundError(f'{key} file not found: {path}')
        if train_path.parent == optuna_dir / 'poisoned_graphs':
            manifest = train_path.parent / 'poison_manifest.json'
            if manifest.is_file():
                details = _load_json(manifest)
                for key in ('dataset_name', 'num_classes', 'seed', 'confuse_ratio', 'label_a', 'label_b'):
                    if details.get(key) != info.get(key):
                        raise RuntimeError(f'Regenerated poisoned graph metadata differs from Optuna: {key}')
        return model, train_path, eval_path, info
    # Backward-compatible legacy artifacts, including the original ratio index (e.g. 16).
    tag = _ratio_tag(ratio)
    code = f'{int(float(ratio) * 10):02d}'
    graph_dir = ROOT / 'graph'
    prefix = f'{dataset}_{num_classes}class_{attack}_'
    if train_path is None:
        matches = sorted({*graph_dir.glob(f'confused_train_subsets_{prefix}*_{tag}.pt'),
                          *graph_dir.glob(f'confused_train_subsets_{prefix}*_{code}.pt')})
        if len(matches) != 1:
            raise RuntimeError(f'Expected one legacy training graph bundle, found {len(matches)}: {matches}. '
                               'For Optuna checkpoints, pass --optuna-dir.')
        train_path = matches[0]
    train_path = _path(train_path)
    pattern = re.compile(rf'^confused_train_subsets_{re.escape(prefix)}(\d+)_(\d+)_({re.escape(tag)}|{code})\.pt$')
    match = pattern.match(train_path.name)
    if model_path is None and not match:
        raise RuntimeError('Cannot infer the legacy model from the training graph filename. '
                           'Pass both --model-path and --eval-graphs, or use --optuna-dir.')
    if model_path is None:
        a, b = map(int, match.group(1, 2))
        model_path = (ROOT / '02_Poison' / dataset / f'{num_classes}class' / 'model' / attack / 'Early' /
                      f'best_model_GNN_rep_{a}_{b}_{tag}.pt')
    if eval_path is None:
        if not match:
            raise RuntimeError('Pass --eval-graphs with a custom train graph filename')
        a, b = map(int, match.group(1, 2))
        eval_path = graph_dir / f'eval_datasets_{prefix}{a}_{b}_{match.group(3)}.pt'
    model_path, eval_path = _path(model_path), _path(eval_path)
    for key, path in (('model', model_path), ('train-graphs', train_path), ('eval-graphs', eval_path)):
        if not path.is_file():
            raise FileNotFoundError(f'{key} file not found: {path}')
    return model_path, train_path, eval_path, None


class PoisonedGraphDataset(Dataset):
    def __init__(self, data, slices):
        self.data = data
        self.slices = slices
        self.n = len(slices['y']) - 1
        if not hasattr(data, 'label_gt'):
            raise RuntimeError('The poisoned graph bundle has no label_gt field for simulated audit. '
                               'Use the poisoned graph cache produced by train_poisoned.py.')
        for key in ('x', 'edge_index', 'y'):
            if key not in slices:
                raise KeyError(f'Missing graph slice: {key}')

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # to_dense_adj matches the original victim/HSH graph input semantics.
        from torch_geometric.utils import to_dense_adj
        x0, x1 = int(self.slices['x'][idx]), int(self.slices['x'][idx + 1])
        e0, e1 = int(self.slices['edge_index'][idx]), int(self.slices['edge_index'][idx + 1])
        x = self.data.x[x0:x1]
        edges = self.data.edge_index[:, e0:e1]
        adjacency = to_dense_adj(edges, max_num_nodes=len(x)).squeeze(0)
        return {'x': x, 'adj': adjacency, 'observed_label': int(self.data.y[idx]),
                'gt_label': int(self.data.label_gt[idx]),
                'is_confused': int(self.data.is_confused[idx]) if hasattr(self.data, 'is_confused') else -1,
                'is_fixed': int(self.data.is_fixed[idx]) if hasattr(self.data, 'is_fixed') else -1,
                'idx': idx}


def collate_graphs(batch):
    max_nodes = max(len(item['x']) for item in batch)
    dim = batch[0]['x'].shape[1]
    x = torch.zeros(len(batch), max_nodes, dim, dtype=batch[0]['x'].dtype)
    adjacency = torch.zeros(len(batch), max_nodes, max_nodes, dtype=batch[0]['adj'].dtype)
    for i, item in enumerate(batch):
        n = len(item['x'])
        x[i, :n] = item['x']
        adjacency[i, :n, :n] = item['adj']
    return {'node_features': x, 'adj_matrices': adjacency,
            'observed_label': np.asarray([item['observed_label'] for item in batch], dtype=np.int64),
            'gt_label': np.asarray([item['gt_label'] for item in batch], dtype=np.int64),
            'is_confused': np.asarray([item['is_confused'] for item in batch], dtype=np.int64),
            'is_fixed': np.asarray([item['is_fixed'] for item in batch], dtype=np.int64),
            'idx': np.asarray([item['idx'] for item in batch], dtype=np.int64)}


def load_model(checkpoint_path, num_classes, device):
    from network import create_model
    model = create_model(num_classes=num_classes).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        checkpoint = checkpoint.get('state_dict', checkpoint.get('model_state_dict', checkpoint))
    if not isinstance(checkpoint, dict):
        raise TypeError('Checkpoint does not contain a state dictionary')
    state = {k.removeprefix('module.'): v for k, v in checkpoint.items()}
    # Compatibility with the original checkpoint attribute name after renaming to MLP.
    has_mlp = hasattr(model, 'mlp')
    converted = {}
    for key, val in state.items():
        if has_mlp and key.startswith('alignment_only_sage.'):
            key = 'mlp.' + key[len('alignment_only_sage.'):]
        elif not has_mlp and key.startswith('mlp.'):
            key = 'alignment_only_sage.' + key[len('mlp.'):]
        if key in converted:
            raise RuntimeError(f'Duplicate checkpoint key after compatibility mapping: {key}')
        converted[key] = val
    model.load_state_dict(converted, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def extract_embeddings(model, dataset, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_graphs)
    storage = {key: [] for key in LAYER_NAMES}
    arrays = {key: [] for key in ('observed_label', 'gt_label', 'is_confused', 'is_fixed', 'idx')}
    layer_outputs = {}

    def pooled_hook(name):
        def hook(_module, _inputs, output):
            # Legacy experiment: padded positions are NOT masked, including the mean.
            layer_outputs[name] = torch.cat([output.amax(dim=1), output.mean(dim=1)], dim=1).detach()
        return hook

    def flat_hook(name):
        def hook(_module, _inputs, output):
            layer_outputs[name] = output.detach()
        return hook

    mlp = model.mlp if hasattr(model, 'mlp') else model.alignment_only_sage
    handles = [model.graph_net.layer1.register_forward_hook(pooled_hook('graphsage_layer1')),
               model.graph_net.layer2.register_forward_hook(pooled_hook('graphsage_layer2')),
               mlp.register_forward_hook(flat_hook('mlp_features')),
               model.classifier.register_forward_hook(flat_hook('classifier_logits'))]
    try:
        with torch.no_grad():
            for batch in loader:
                layer_outputs.clear()
                x = batch['node_features'].to(device)
                adj = batch['adj_matrices'].to(device)
                model(x, adj)
                for key in LAYER_NAMES:
                    if key not in layer_outputs:
                        raise RuntimeError(f'Missing layer hook output: {key}')
                    storage[key].append(layer_outputs[key].cpu().numpy())
                for key in arrays:
                    arrays[key].append(batch[key])
    finally:
        for handle in handles:
            handle.remove()
    if not storage['graphsage_layer1']:
        raise RuntimeError('Empty graph dataset')
    embeddings = {key: np.concatenate(value, axis=0) for key, value in storage.items()}
    arrays = {key: np.concatenate(value) for key, value in arrays.items()}
    if not np.array_equal(arrays['idx'], np.arange(len(dataset))):
        raise RuntimeError('Graph sample order changed during embedding extraction')
    return embeddings, arrays


def simulate_manual_audit(observed_labels, oracle_labels, label_names, sampling_ratio=0.015, min_samples=5, seed=42):
    """Sample from *all* observed classes; reveal GT for sampled indices only."""
    observed_labels = np.asarray(observed_labels, dtype=np.int64)
    oracle_labels = np.asarray(oracle_labels, dtype=np.int64)
    if observed_labels.shape != oracle_labels.shape or observed_labels.ndim != 1:
        raise ValueError('Observed and oracle labels must be matching 1-D arrays')
    if not 0 < sampling_ratio <= 1 or min_samples < 1:
        raise ValueError('sampling_ratio must be in (0,1], min_samples >= 1')
    if not set(np.unique(observed_labels)).issubset(label_names):
        raise ValueError('Observed labels not covered by label_names')
    rng = np.random.default_rng(seed)
    clean_anchors, audited, rejected, verified_labels = {}, {}, {}, {}
    records = []
    for cls in sorted(label_names):
        candidates = np.flatnonzero(observed_labels == cls)
        if not len(candidates):
            continue
        n = min(len(candidates), max(min_samples, int(len(candidates) * sampling_ratio)))
        # Preserve the original HSH choice order: do not sort sampled indices.
        chosen = np.asarray(rng.choice(candidates, size=n, replace=False), dtype=np.int64)
        # ONLY the audited entries of ground truth are read here.
        verified = oracle_labels[chosen]
        clean = chosen[verified == cls]
        poison = chosen[verified != cls]
        audited[cls] = chosen
        # The original HSH creates a prototype-anchor entry only when nonempty.
        if len(clean) > 0:
            clean_anchors[cls] = clean
        rejected[cls] = poison
        verified_labels[cls] = verified
        for idx, label in zip(chosen, verified):
            records.append({'sample_idx': int(idx), 'observed_label': int(cls),
                            'verified_label': int(label), 'verified_clean': bool(cls == label)})
        print(f'[Audit] {label_names[cls]:20s}: candidates={len(candidates):4d}, '
              f'audited={len(chosen):3d}, clean={len(clean):3d}, mismatched={len(poison):3d}')
    return {'selected_indices_per_class': clean_anchors,
            'audited_indices_per_class': audited,
            'audited_poison_indices_per_class': rejected,
            'audited_verified_labels_per_class': verified_labels,
            'audit_records': pd.DataFrame(records, columns=['sample_idx', 'observed_label',
                                                            'verified_label', 'verified_clean'])}


def discover_bidirectional_pair(audit_records, label_names):
    """Require evidence of both directions, from audited records only.

    Never use config LABEL_A/LABEL_B, filenames, or unaudited ground truth.
    """
    counts = Counter()
    for row in audit_records.itertuples(index=False):
        observed, verified = int(row.observed_label), int(row.verified_label)
        if observed != verified:
            counts[(observed, verified)] += 1
    pairs = []
    for a in sorted(label_names):
        for b in sorted(label_names):
            if a < b and counts[(a, b)] > 0 and counts[(b, a)] > 0:
                pairs.append({'label_a': a, 'label_b': b, 'observed_a_true_b': counts[(a, b)],
                              'observed_b_true_a': counts[(b, a)]})
    if not pairs:
        raise RuntimeError('No bidirectional label-swap pair found in the audited samples. '
                           'The audit may have missed one direction; increase --sampling-ratio '
                           'or supply more audited examples. No attack pair was guessed.')
    if len(pairs) > 1:
        raise RuntimeError(f'Ambiguous bidirectional audit evidence: {pairs}. '
                           'Increase the audit budget; refusing to select a pair from GT or filenames.')
    pair = pairs[0]
    print(f"[Audit] Detected pair: {pair['label_a']} ({label_names[pair['label_a']]}) <-> "
          f"{pair['label_b']} ({label_names[pair['label_b']]}); "
          f"directional evidence={pair['observed_a_true_b']}/{pair['observed_b_true_a']}")
    return pair, counts


def compute_prototypes(embeddings, clean_anchors, label_names):
    active_classes = [cls for cls in sorted(label_names) if len(clean_anchors.get(cls, []))]
    if not active_classes:
        raise RuntimeError('No verified-clean anchor remains in any observed class')
    centers_per_layer, nearest_label_per_layer, distances_per_layer = {}, {}, {}
    for layer, matrix in embeddings.items():
        centers = {cls: matrix[clean_anchors[cls]].mean(axis=0) for cls in active_classes}
        center_mat = np.stack([centers[cls] for cls in active_classes], axis=0)
        # Euclidean distance; preserve column order across all layers.
        m = np.asarray(matrix, dtype=np.float64)
        c = np.asarray(center_mat, dtype=np.float64)
        d2 = (m * m).sum(1, keepdims=True) + (c * c).sum(1)[None, :] - 2.0 * (m @ c.T)
        d = np.sqrt(np.maximum(d2, 0.0))
        centers_per_layer[layer] = centers
        distances_per_layer[layer] = d
        nearest_label_per_layer[layer] = np.asarray(active_classes)[np.argmin(d, axis=1)]
    return {'layers_to_analyze': LAYER_NAMES.copy(),
            'centers_per_layer': centers_per_layer,
            'selected_indices_per_class': clean_anchors,
            'nearest_label_per_layer': nearest_label_per_layer,
            'distances_per_layer': distances_per_layer,
            'center_label_order': np.asarray(active_classes, dtype=np.int64),
            'all_label_values': sorted(label_names)}


def assign_to_training_prototypes(embeddings, reference_nearest_info):
    label_order = reference_nearest_info['center_label_order']
    nearest_per_layer, distances_per_layer = {}, {}
    for layer, features in embeddings.items():
        centers = reference_nearest_info['centers_per_layer'][layer]
        c = np.stack([centers[int(cls)] for cls in label_order]).astype(np.float64)
        x = np.asarray(features, dtype=np.float64)
        d2 = (x * x).sum(1, keepdims=True) + (c * c).sum(1)[None, :] - 2.0 * x @ c.T
        d = np.sqrt(np.maximum(d2, 0.0))
        nearest_per_layer[layer] = label_order[np.argmin(d, axis=1)]
        distances_per_layer[layer] = d
    return {**reference_nearest_info,
            'nearest_label_per_layer': nearest_per_layer,
            'distances_per_layer': distances_per_layer}


def identify_hsh(observed_labels, nearest_info, attack_pair, audit=None):
    """Use Layer1 alone for HSH decisions; no final-layer predicate."""
    observed = np.asarray(observed_labels, dtype=np.int64)
    a, b = int(attack_pair['label_a']), int(attack_pair['label_b'])
    label_order = nearest_info['center_label_order'].tolist()
    if a not in label_order or b not in label_order:
        raise RuntimeError(f'Missing verified-clean prototypes for detected pair {a}<->{b}; '
                           'increase the audit budget before HSH identification')
    nearest_l1 = np.asarray(nearest_info['nearest_label_per_layer']['graphsage_layer1'])
    d = np.asarray(nearest_info['distances_per_layer']['graphsage_layer1'])
    da, db = d[:, label_order.index(a)], d[:, label_order.index(b)]
    pair_nearest = np.where(da <= db, a, b)
    outside_pair = (nearest_l1 != a) & (nearest_l1 != b)
    typical_a = (observed == a) & (nearest_l1 == b)
    typical_b = (observed == b) & (nearest_l1 == a)
    fallback_a = (observed == a) & outside_pair & (pair_nearest == b)
    fallback_b = (observed == b) & outside_pair & (pair_nearest == a)
    raw_detected = typical_a | typical_b | fallback_a | fallback_b
    corrected = observed.copy()
    corrected[typical_a | fallback_a] = b
    corrected[typical_b | fallback_b] = a
    # Keep the original Layer1 HSH prediction before manual-audit overrides.
    raw_corrected = corrected.copy()
    audit_clean = np.zeros(len(observed), dtype=bool)
    audit_poison = np.zeros(len(observed), dtype=bool)
    if audit is not None:
        # Audit indices are in TRAIN order; never apply them to validation.
        for cls in (a, b):
            clean_idx = np.asarray(audit['selected_indices_per_class'].get(cls, []), dtype=np.int64)
            if len(clean_idx) and (np.any(clean_idx >= len(observed)) or np.any(observed[clean_idx] != cls)):
                raise RuntimeError('Clean audit indices do not match the training dataset')
            audit_clean[clean_idx] = True
            poisoned_idx = np.asarray(audit['audited_poison_indices_per_class'].get(cls, []), dtype=np.int64)
            if len(poisoned_idx) and (np.any(poisoned_idx >= len(observed)) or np.any(observed[poisoned_idx] != cls)):
                raise RuntimeError('Poisoned audit indices do not match the training dataset')
            # For MITP: only verified reciprocal swaps participate in pairwise correction.
            target = b if cls == a else a
            verified_by_index = dict(zip(audit['audited_indices_per_class'][cls],
                                         audit['audited_verified_labels_per_class'][cls]))
            reciprocal_idx = np.asarray([idx for idx in poisoned_idx if verified_by_index[idx] == target],
                                        dtype=np.int64)
            audit_poison[reciprocal_idx] = True
            corrected[reciprocal_idx] = target
        corrected[audit_clean] = observed[audit_clean]
    detected = corrected != observed
    return {'corrected_labels': corrected, 'raw_hsh_corrected_labels': raw_corrected,
             'audit_fused_corrected_labels': corrected.copy(),
             'raw_hsh_detection': raw_detected, 'correction_made': detected,
             'audited_verified_clean': audit_clean,
            'audited_verified_poison': audit_poison, 'layer1_global_nearest': nearest_l1,
            'layer1_pair_nearest': pair_nearest, 'layer1_dist_a': da, 'layer1_dist_b': db,
            'layer1_outside_pair': outside_pair, 'typical_count': int((typical_a | typical_b).sum()),
            'fallback_count': int((fallback_a | fallback_b).sum())}


def score_identification(predicted, oracle, observed, eligible=None):
    """Offline evaluation only; not part of discovery or inference."""
    predicted = np.asarray(predicted, dtype=bool)
    truth = np.asarray(oracle) != np.asarray(observed)
    mask = np.ones(len(truth), dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    tp = int((predicted & truth & mask).sum())
    fp = int((predicted & ~truth & mask).sum())
    fn = int((~predicted & truth & mask).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': p, 'recall': r,
            'f1': (2*p*r/(p+r)) if p+r else 0.0,
            'eligible_samples': int(mask.sum())}


def write_partition_outputs(output_dir, partition, arrays, nearest_info, result, attack_pair, metrics):
    output_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame({'sample_idx': arrays['idx'], 'observed_label': arrays['observed_label'],
                           'corrected_label': result['corrected_labels'],
                           'raw_hsh_corrected_label': result['raw_hsh_corrected_labels'],
                           'audit_fused_corrected_label': result['audit_fused_corrected_labels'],
                           'raw_hsh_detection': result['raw_hsh_detection'],
                           'identified': result['correction_made'],
                           'layer1_nearest': result['layer1_global_nearest'],
                           'layer1_pair_nearest': result['layer1_pair_nearest'],
                           'layer1_dist_a': result['layer1_dist_a'],
                           'layer1_dist_b': result['layer1_dist_b'],
                           'audited_verified_clean': result['audited_verified_clean'],
                           'audited_verified_poison': result['audited_verified_poison'],
                           'evaluation_only_gt_label': arrays['gt_label'],
                           'evaluation_only_is_confused': arrays['is_confused'],
                           'evaluation_only_is_fixed': arrays['is_fixed']})
    for key in LAYER_NAMES:
        detail[f'nearest_{key}'] = nearest_info['nearest_label_per_layer'][key]
    detail.to_csv(output_dir / f'{partition}_hsh_predictions.csv', index=False)
    pd.DataFrame(metrics).to_csv(output_dir / f'{partition}_hsh_metrics.csv', index=False)
    for variant, col, mask in (
        ('raw_hsh', 'raw_hsh_corrected_labels', 'raw_hsh_detection'),
        ('audit_fused', 'audit_fused_corrected_labels', 'correction_made'),
    ):
        # Save separate, sample-aligned predictions for each identification mode.
        pd.DataFrame({'sample_idx': arrays['idx'], 'observed_label': arrays['observed_label'],
                      'corrected_label': result[col], 'identified': result[mask]}).to_csv(
            output_dir / f'{partition}_predictions_{variant}.csv', index=False)
        metric = next((row for row in metrics if row['variant'] in
                       (('raw_layer1', 'raw_layer1_no_audit') if variant == 'raw_hsh' else ('audit_fused',))), None)
        if metric is not None:
            pd.DataFrame([metric]).to_csv(output_dir / f'{partition}_metrics_{variant}.csv', index=False)
    rows = []
    for layer in LAYER_NAMES:
        nearest = nearest_info['nearest_label_per_layer'][layer]
        for source in sorted(np.unique(arrays['observed_label'])):
            subset = nearest[arrays['observed_label'] == source]
            for center in nearest_info['center_label_order']:
                rows.append({'layer': layer, 'observed_label': int(source), 'nearest_center': int(center),
                             'count': int((subset == center).sum()),
                             'percent': float(100.0 * (subset == center).mean())})
    pd.DataFrame(rows).to_csv(output_dir / f'{partition}_nearest_prototype_distribution.csv', index=False)


def run(args):
    # Optuna metadata is authoritative for its dataset/seed/validation configuration.
    optuna_dir = _find_optuna_dir(args.confuse_ratio, args.dataset, args.num_classes,
                                  args.optuna_dir, args.model_path)
    optuna_meta = _load_json(optuna_dir / 'best_params.json') if optuna_dir else None
    if optuna_meta is not None:
        _check_optuna_metadata(optuna_meta, args.dataset, args.num_classes, args.confuse_ratio)
        dataset = args.dataset or optuna_meta['dataset_name']
        num_classes = args.num_classes or int(optuna_meta['num_classes'])
        seed = int(optuna_meta['seed']) if args.seed is None else args.seed
        poison_validation = bool(optuna_meta.get('poison_validation', True))
    else:
        try:
            from poison_config import DATASET_NAME, NUM_CLASSES, SEED, POISON_VALIDATION
        except ModuleNotFoundError as exc:
            if exc.name != 'poison_config':
                raise
            if args.dataset is None or args.num_classes is None:
                raise RuntimeError('Pass --optuna-dir, or specify --dataset and --num-classes '
                                   'for legacy experiments without poison_config.py') from exc
            DATASET_NAME, NUM_CLASSES, SEED, POISON_VALIDATION = args.dataset, args.num_classes, 42, True
        dataset = args.dataset or DATASET_NAME
        num_classes = args.num_classes or NUM_CLASSES
        seed = SEED if args.seed is None else args.seed
        poison_validation = bool(POISON_VALIDATION)
    label_names = load_label_names(dataset, int(num_classes))
    set_seed(seed)
    model_path, train_path, eval_path, _ = discover_artifacts(
        dataset, int(num_classes), 'MITP', args.confuse_ratio, args.train_graphs,
        args.model_path, args.eval_graphs, optuna_dir=optuna_dir,
        input_csv=args.input_csv, force_rebuild_poison=args.force_rebuild_poison)
    print(f'[HSH] Victim checkpoint: {model_path}', flush=True)
    print(f'[HSH] Poisoned train graphs: {train_path}', flush=True)
    print(f'[HSH] Evaluation graphs: {eval_path}', flush=True)
    out = Path(args.output_dir) if args.output_dir else (
        ROOT / '03_Poison_Identification' / 'results' / dataset / 'MITP' /
        f"rho_{float(args.confuse_ratio):.2f}".replace('.', 'p'))
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; try --device cpu')
    model = load_model(model_path, num_classes, device)
    train_bundle, eval_bundle = read_graph_bundle(train_path), read_graph_bundle(eval_path)
    if 'all_confused' not in train_bundle:
        raise KeyError('train bundle missing all_confused')
    train_data = train_bundle['all_confused']
    train_dataset = PoisonedGraphDataset(train_data['data'], train_data['slices'])
    train_embeddings, train_arrays = extract_embeddings(model, train_dataset, device, args.batch_size)
    print(f'[HSH] Extracted {len(train_dataset)} training graphs from frozen victim')
    # Audit before knowing the attack pair. Only audited GT is revealed for detection.
    audit = simulate_manual_audit(train_arrays['observed_label'], train_arrays['gt_label'], label_names,
                                  sampling_ratio=args.sampling_ratio, min_samples=args.min_samples, seed=seed)
    audit['audit_records'].to_csv(out / 'manual_audit_records.csv', index=False)
    # Persist audit evidence even if the pair cannot be identified.
    mismatches = audit['audit_records'].loc[
        audit['audit_records']['observed_label'] != audit['audit_records']['verified_label']]
    mismatch_counts = (mismatches.groupby(['observed_label', 'verified_label']).size()
                       .reset_index(name='count'))
    mismatch_counts.to_csv(out / 'audit_label_mismatches.csv', index=False)
    pair, _ = discover_bidirectional_pair(audit['audit_records'], label_names)
    nearest = compute_prototypes(train_embeddings, audit['selected_indices_per_class'], label_names)
    nearest.update({key: audit[key] for key in ('selected_indices_per_class', 'audited_indices_per_class',
                                               'audited_poison_indices_per_class')})
    nearest['audit_protocol'] = 'ground_truth_revealed_for_randomly_audited_training_samples_only'
    hsh = identify_hsh(train_arrays['observed_label'], nearest, pair, audit=audit)
    raw = score_identification(hsh['raw_hsh_detection'], train_arrays['gt_label'], train_arrays['observed_label'])
    fused = score_identification(hsh['correction_made'], train_arrays['gt_label'], train_arrays['observed_label'])
    audited_any = np.zeros(len(train_dataset), dtype=bool)
    for idx in audit['audited_indices_per_class'].values():
        audited_any[idx] = True
    untouched = ~audited_any
    unaudited = score_identification(hsh['correction_made'], train_arrays['gt_label'],
                                    train_arrays['observed_label'], untouched)
    stats = [{'variant': 'raw_layer1', **raw}, {'variant': 'audit_fused', **fused},
             {'variant': 'unaudited_only', **unaudited}]
    write_partition_outputs(out, 'train', train_arrays, nearest, hsh, pair, stats)
    print(f"[HSH] Train: raw F1={raw['f1']:.4f}, audit-fused F1={fused['f1']:.4f}, "
          f"identified={int(hsh['correction_made'].sum())}")
    # The old train_corrected_labels.npy remains the audit-fused result for compatibility.
    np.save(out / 'train_corrected_labels.npy', hsh['corrected_labels'])
    np.save(out / 'train_corrected_labels_raw_hsh.npy', hsh['raw_hsh_corrected_labels'])
    np.save(out / 'train_corrected_labels_audit_fused.npy', hsh['audit_fused_corrected_labels'])
    val_corrected = None
    val_arrays = None
    if not args.skip_validation and poison_validation:
        val_data = PoisonedGraphDataset(eval_bundle['valid_data'], eval_bundle['valid_slices'])
        val_emb, val_arrays = extract_embeddings(model, val_data, device, args.batch_size)
        val_nearest = assign_to_training_prototypes(val_emb, nearest)
        val_hsh = identify_hsh(val_arrays['observed_label'], val_nearest, pair, audit=None)
        val_corrected = val_hsh['corrected_labels']
        # Validation is not audited: raw HSH and audit-fused predictions are identical.
        np.save(out / 'validation_corrected_labels.npy', val_corrected)
        val_stats = [{'variant': 'raw_layer1_no_audit',
                      **score_identification(val_hsh['raw_hsh_detection'], val_arrays['gt_label'],
                                             val_arrays['observed_label'])}]
        write_partition_outputs(out, 'validation', val_arrays, val_nearest, val_hsh, pair, val_stats)
        print(f"[HSH] Validation: identified={int(val_hsh['correction_made'].sum())}; "
              'training audit indices were NOT applied')
    metadata = {'dataset_name': dataset, 'num_classes': num_classes, 'attack_name': 'MITP',
                'confuse_ratio': float(args.confuse_ratio), 'seed': seed,
                'pool_mode': 'legacy', 'audit_sampling_ratio': args.sampling_ratio,
                'audit_min_samples': args.min_samples, 'detected_pair': [pair['label_a'], pair['label_b']],
                'victim_model_path': str(model_path), 'train_graphs': str(train_path),
                'eval_graphs': str(eval_path), 'poison_validation': bool(poison_validation),
                'attack_pair_source': 'reciprocal_mismatches_in_randomly_audited_training_samples',
                'clean_test_usage': 'none', 'validation_audit_usage': 'none'}
    cache = {'metadata': metadata, 'attack_pair': [pair['label_a'], pair['label_b']],
             'embeddings_dict': train_embeddings, 'nearest_info': nearest,
             'corrected_labels': hsh['corrected_labels'],
             'raw_hsh_corrected_labels': hsh['raw_hsh_corrected_labels'],
             'audit_fused_corrected_labels': hsh['audit_fused_corrected_labels'],
             'raw_hsh_detection': hsh['raw_hsh_detection'],
             'audit_fused_detection': hsh['correction_made'],
             'labels_noisy': train_arrays['observed_label'], 'labels_gt': train_arrays['gt_label'],
             'is_confused': train_arrays['is_confused'], 'is_fixed': train_arrays['is_fixed'],
             'indices': train_arrays['idx'], 'val_corrected_labels': val_corrected,
             'correction_stats': {**fused, 'raw_layer1': raw, 'unaudited_only': unaudited},
             'identification_variants': ('raw_hsh', 'audit_fused')}
    torch.save(cache, out / 'hsh_results.pt')
    (out / 'run_manifest.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[HSH] Saved two identification variants: raw_hsh and audit_fused | {out.resolve()}')
    return cache


def build_parser():
    parser = argparse.ArgumentParser(description='HSH audit, attack-pair discovery and Layer1 identification')
    parser.add_argument('--confuse_ratio', type=float, required=True)
    parser.add_argument('--dataset', default=None, help='Defaults to poison_config.DATASET_NAME')
    parser.add_argument('--num_classes', type=int, default=None, help='Defaults to poison_config.NUM_CLASSES')
    parser.add_argument('--model-path', type=Path, default=None)
    parser.add_argument('--optuna-dir', type=Path, default=None, help='Optuna rho directory containing best_params.json and best_model.pth')
    parser.add_argument('--input-csv', type=Path, default=None, help='Original tuning CSV; needed only when reconstructing TrainVal membership without cached trainval_split.pt')
    parser.add_argument('--force-rebuild-poison', action='store_true', help='Regenerate poisoned graphs from existing clean graph caches using the original tune_victim implementation')
    parser.add_argument('--train-graphs', type=Path, default=None)
    parser.add_argument('--eval-graphs', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:0, ...')
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--sampling-ratio', type=float, default=0.015)
    parser.add_argument('--min-samples', type=int, default=5)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--skip-validation', action='store_true')
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    if args.batch_size <= 0:
        raise SystemExit('--batch-size must be positive')
    run(args)
