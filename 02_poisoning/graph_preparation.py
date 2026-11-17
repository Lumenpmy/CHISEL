
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / '02_poisoning'))
from NewGraphDataset import GraphMitDataset


def prepare_graph_datasets_once(seed=42, num_counts=10, force_reprocess=False,
                                dataset_name='CICIDS2017', num_classes=8,
                                poison_validation=False, input_csv=None):
    """Create graph caches using the original training split and graph builder.

    For poison_validation=True, build Train+Valid *after* fitting normalization
    on Train only, and save the original membership of every surviving graph.
    Subsequent poisoning occurs in the caller, not in this function.

    Returns the graph-cache directory as a string, as expected by the tuner.
    """
    dataset_name = str(dataset_name)
    num_classes, num_counts, seed = int(num_classes), int(num_counts), int(seed)
    input_path = (Path(input_csv) if input_csv is not None else
                  Path('01_feature_extract') / f'{dataset_name}_{num_classes}_class.csv')
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    input_path = input_path.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f'Input flow CSV not found: {input_path}')

    cache_dir = PROJECT_ROOT / f'cached_graph_datasets_{dataset_name}_{num_classes}class'
    graph_root = PROJECT_ROOT / 'graph' / dataset_name / f'{num_classes}class'
    train_stats_path = graph_root / 'normalization_stats.pt'
    expected_files = ['train_graph.pt', 'test_graph.pt']
    expected_files += (['trainval_graph.pt', 'trainval_split.pt'] if poison_validation
                       else ['valid_graph.pt'])
    meta_path = cache_dir / 'graph_cache_meta.json'
    signature = {
        'format_version': 1, 'dataset_name': dataset_name, 'num_classes': num_classes,
        'seed': seed, 'num_counts': num_counts, 'poison_validation': bool(poison_validation),
        'input_csv': str(input_path), 'input_csv_size': input_path.stat().st_size,
        'input_csv_mtime_ns': input_path.stat().st_mtime_ns,
    }

    cache_complete = all((cache_dir / name).is_file() for name in expected_files)
    if cache_complete and not force_reprocess and meta_path.is_file():
        try:
            with meta_path.open('r', encoding='utf-8') as f:
                old_signature = json.load(f)
        except (OSError, ValueError):
            old_signature = None
        if old_signature == signature:
            print(f'[Graph preparation] Reusing cache: {cache_dir}', flush=True)
            return str(cache_dir)
    if force_reprocess:
        print('[Graph preparation] Force reprocessing requested.', flush=True)
    elif cache_complete:
        print('[Graph preparation] Existing graph cache has missing/mismatched metadata; rebuilding.', flush=True)
    else:
        print('[Graph preparation] Graph cache incomplete; building.', flush=True)

    # PyG InMemoryDataset skips process() when processed/data.pt already exists.
    # Invalidate BOTH the exported cache and its underlying PyG processed cache
    # whenever rebuilding, so old graphs/normalization cannot be silently reused.
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'valid', 'trainval', 'test'):
        root = graph_root / split
        if root.exists():
            shutil.rmtree(root)
    if train_stats_path.exists():
        train_stats_path.unlink()

    print(f'[Graph preparation] CSV: {input_path}', flush=True)
    df = pd.read_csv(input_path)
    df_train, df_temp = train_test_split(df, test_size=0.2, random_state=seed,
                                         stratify=df['label'])
    df_valid, df_test = train_test_split(df_temp, test_size=0.5, random_state=seed,
                                         stratify=df_temp['label'])
    print(f'[Graph preparation] Raw rows: Train={len(df_train)}, '
          f'Valid={len(df_valid)}, Test={len(df_test)}', flush=True)

    # Keep the ORIGINAL label dictionary and GraphMitDataset processing rules.
    # The class itself handles the 13 node features and burst-graph edges.
    label_dict = {f'label{i}': i for i in range(1, 15)}

    def build_graph(name, frame, mode, output_name):
        dataset = GraphMitDataset(root=str(graph_root / name), label_dict=label_dict,
                                  node_counts=num_counts, src_data=frame, mode=mode,
                                  train_stats_path=str(train_stats_path))
        torch.save({'data': dataset._data, 'slices': dataset.slices},
                   cache_dir / output_name, _use_new_zipfile_serialization=True)
        print(f'[Graph preparation] {name}: {len(dataset)} graphs -> {output_name}', flush=True)
        return dataset

    # As in the original training script, Train alone computes mean/std.
    build_graph('train', df_train, 'train', 'train_graph.pt')
    if poison_validation:
        train_df_indices = set(df_train.index.tolist())
        valid_df_indices = set(df_valid.index.tolist())
        # Do not reset the original DataFrame index: graph membership relies on it.
        df_trainval = pd.concat([df_train, df_valid], axis=0)
        trainval = build_graph('trainval', df_trainval, 'valid', 'trainval_graph.pt')
        index_path = graph_root / 'trainval' / 'processed' / 'valid_indices_valid.csv'
        graph_df_indices = pd.read_csv(index_path)['valid_indices'].tolist()
        if len(graph_df_indices) != len(trainval):
            raise RuntimeError(f'TrainVal graph/index mismatch: '
                               f'{len(trainval)} graphs vs {len(graph_df_indices)} indices')
        train_graph_indices, valid_graph_indices = [], []
        for graph_idx, df_idx in enumerate(graph_df_indices):
            if df_idx in train_df_indices:
                train_graph_indices.append(graph_idx)
            elif df_idx in valid_df_indices:
                valid_graph_indices.append(graph_idx)
            else:
                raise RuntimeError(f'TrainVal graph {graph_idx} has unknown original row {df_idx}')
        if len(train_graph_indices) + len(valid_graph_indices) != len(trainval):
            raise RuntimeError('Train+Valid graph membership does not cover TrainVal')
        torch.save({'train_indices': train_graph_indices,
                    'valid_indices': valid_graph_indices}, cache_dir / 'trainval_split.pt')
        print(f'[Graph preparation] TrainVal membership: '
              f'Train={len(train_graph_indices)}, Valid={len(valid_graph_indices)}', flush=True)
    else:
        build_graph('valid', df_valid, 'valid', 'valid_graph.pt')
    build_graph('test', df_test, 'test', 'test_graph.pt')

    # Only complete builds receive matching metadata; interrupted builds rebuild.
    with meta_path.open('w', encoding='utf-8') as f:
        json.dump(signature, f, indent=2, ensure_ascii=False)
    print(f'[Graph preparation] Ready: {cache_dir}', flush=True)
    return str(cache_dir)
