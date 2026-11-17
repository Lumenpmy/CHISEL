"""Five-GPU Optuna search: one independent white-box MITP trial per GPU."""
import argparse
import contextlib
import copy
import gc
import json
import math
import os
import queue
import random
import shutil
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from functools import partial
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
import optuna
from scipy.spatial.distance import cdist
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from torch.utils.data import DataLoader, Dataset, Subset
from torch_geometric.utils import to_dense_adj
from torch_geometric.data.data import DataEdgeAttr
from tqdm import trange
# Resolve the model and graph modules independently of the current directory.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '02_poisoning'))
from network import create_model, GraphSAGENetwork
from NewGraphDataset import GraphMitDataset
from graph_preparation import prepare_graph_datasets_once

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
torch.serialization.add_safe_globals([DataEdgeAttr])

# The white-box tuning experiment uses CICIDS2018, with DoS-Slowloris / Benign.
seed = 42
fix_ratio = 0.0
dataset_name = 'CICIDS2018'
num_classes = 9
num_counts = 10
poison_validation = True
label_names = {1: 'Botnet', 2: 'BruteForce-SSH', 3: 'DDoS-HOIC',
               4: 'DDoS-LOIC-HTTP', 5: 'DoS-GoldenEye', 6: 'DoS-Hulk',
               7: 'DoS-SlowHTTPTest', 8: 'DoS-Slowloris', 9: 'Benign'}
label_a = 8
label_b = 9
NUM_TRIALS = 50
RESULT_DIR = f'optuna_results/{dataset_name}/{num_classes}class/{label_a}_{label_b}'

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

class GraphTokenSingleGPUClass:

    def __init__(self, train_data, valid_data, model, device, lr, weight_decay, ddp_local_batch_size, train_batch_mode='merged'):
        self.train_data = train_data
        self.valid_data = valid_data
        self.model = model
        self.device = device
        self.ddp_local_batch_size = int(ddp_local_batch_size)
        self.train_batch_mode = train_batch_mode
        self.force_microbatch = False
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    def _train_merged(self, batch):
        target = batch['labels'].to(self.device, non_blocking=True).long() - 1
        node_features = batch['node_features'].to(self.device, non_blocking=True)
        adj_matrices = batch['adj_matrices'].to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        out = self.model(node_features, adj_matrices)
        loss = F.cross_entropy(out, target)
        loss.backward()
        self.optimizer.step()

    def _train_micro(self, batch):
        labels_cpu = batch['labels'].long() - 1
        node_cpu = batch['node_features']
        adj_cpu = batch['adj_matrices']
        n = int(labels_cpu.size(0))
        self.optimizer.zero_grad(set_to_none=True)
        for begin in range(0, n, self.ddp_local_batch_size):
            end = min(begin + self.ddp_local_batch_size, n)
            labels = labels_cpu[begin:end].to(self.device, non_blocking=True)
            node = node_cpu[begin:end].to(self.device, non_blocking=True)
            adj = adj_cpu[begin:end].to(self.device, non_blocking=True)
            out = self.model(node, adj)
            (F.cross_entropy(out, labels, reduction='sum') / max(n, 1)).backward()
        self.optimizer.step()

    def _train_rankwise(self, rank_batches):
        self.optimizer.zero_grad(set_to_none=True)
        scale = 1.0 / max(len(rank_batches), 1)
        for batch in rank_batches:
            labels = batch['labels'].to(self.device, non_blocking=True).long() - 1
            node = batch['node_features'].to(self.device, non_blocking=True)
            adj = batch['adj_matrices'].to(self.device, non_blocking=True)
            out = self.model(node, adj)
            (F.cross_entropy(out, labels) * scale).backward()
        self.optimizer.step()

    def train(self, epoch):
        if hasattr(self.train_data.batch_sampler, 'set_epoch'):
            self.train_data.batch_sampler.set_epoch(epoch)
        self.model.train()
        num_batches = 0
        for batch in self.train_data:
            if self.train_batch_mode == 'rankwise':
                self._train_rankwise(batch)
            elif self.force_microbatch:
                self._train_micro(batch)
            else:
                try:
                    self._train_merged(batch)
                except torch.cuda.OutOfMemoryError:
                    print('[OOM fallback] Use local-batch gradient accumulation for subsequent steps', flush=True)
                    self.optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    self.force_microbatch = True
                    self._train_micro(batch)
            num_batches += 1
        return num_batches

    @torch.no_grad()
    def predict(self):
        self.model.eval()
        correct, total_samples, total_loss, num_batches = (0, 0, 0.0, 0)
        for batch in self.valid_data:
            labels = batch['labels'].to(self.device, non_blocking=True).long() - 1
            nodes = batch['node_features'].to(self.device, non_blocking=True)
            adjs = batch['adj_matrices'].to(self.device, non_blocking=True)
            out = self.model(nodes, adjs)
            loss = F.cross_entropy(out, labels)
            correct += int((out.argmax(dim=1) == labels).sum().item())
            total_samples += int(labels.size(0))
            total_loss += float(loss.item())
            num_batches += 1
        return (correct / max(total_samples, 1), total_loss / max(num_batches, 1))

    def save_model(self, path):
        torch.save(self.model.state_dict(), path)

class GraphDataset(Dataset):

    def __init__(self, data, slices):
        self.data = data
        self.slices = slices
        self.num_graphs = len(slices['y']) - 1

    def __len__(self):
        return self.num_graphs

    def __getitem__(self, idx):
        start_x, end_x = (self.slices['x'][idx].item(), self.slices['x'][idx + 1].item())
        start_edge, end_edge = (self.slices['edge_index'][idx].item(), self.slices['edge_index'][idx + 1].item())
        node_features = self.data.x[start_x:end_x]
        edge_index = self.data.edge_index[:, start_edge:end_edge]
        adj_matrix = to_dense_adj(edge_index, max_num_nodes=len(node_features)).squeeze(0)
        label = self.data.y[idx]
        return {'node_features': node_features, 'adj_matrix': adj_matrix, 'label': label, 'label_gt': getattr(self.data, 'label_gt', label)[idx] if hasattr(self.data, 'label_gt') else label, 'is_confused': getattr(self.data, 'is_confused', torch.tensor(0))[idx] if hasattr(self.data, 'is_confused') else 0, 'is_fixed': getattr(self.data, 'is_fixed', torch.tensor(0))[idx] if hasattr(self.data, 'is_fixed') else 0}

def collate_fn1(batch):
    node_features_list = [data['node_features'] for data in batch]
    adj_matrices_list = [data['adj_matrix'] for data in batch]
    labels = torch.tensor([data['label'] for data in batch], dtype=torch.long)
    labels_gt = torch.tensor([data['label_gt'] for data in batch], dtype=torch.long)
    is_confused = torch.tensor([data['is_confused'] for data in batch], dtype=torch.long)
    is_fixed = torch.tensor([data['is_fixed'] for data in batch], dtype=torch.long)
    max_nodes = max((nf.shape[0] for nf in node_features_list))
    node_padded = torch.zeros(len(node_features_list), max_nodes, node_features_list[0].shape[-1])
    adj_padded = torch.zeros(len(adj_matrices_list), max_nodes, max_nodes)
    for i, (node_features, adj_matrix) in enumerate(zip(node_features_list, adj_matrices_list)):
        num_nodes = node_features.shape[0]
        node_padded[i, :num_nodes, :] = node_features
        adj_padded[i, :num_nodes, :num_nodes] = adj_matrix
    return {'node_features': node_padded, 'adj_matrices': adj_padded, 'labels': labels, 'labels_gt': labels_gt, 'is_confused': is_confused, 'is_fixed': is_fixed}

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class GraphDataConfuser:

    def __init__(self, dataset, label_a, label_b, label_names, confuse_ratio, fix_ratio, seed):
        self.dataset = dataset
        self.label_a = label_a
        self.label_b = label_b
        self.label_names = label_names
        self.confuse_ratio = confuse_ratio
        self.fix_ratio = fix_ratio
        self.seed = seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.info = {'label_gt': [], 'label_noisy': [], 'is_confused': [], 'is_fixed': []}

    def extract_graph_features(self):
        print('Extracting graph features...')
        all_features = []
        all_labels = []
        num_graphs = len(self.dataset.slices['y']) - 1
        for idx in range(num_graphs):
            start_x = self.dataset.slices['x'][idx].item()
            end_x = self.dataset.slices['x'][idx + 1].item()
            graph_feature = self.dataset._data.x[start_x:end_x].mean(dim=0).cpu().numpy()
            all_features.append(graph_feature)
            all_labels.append(self.dataset._data.y[idx].item())
        return (np.array(all_features), np.array(all_labels))

    def find_prototype_samples(self, X, labels):
        mask_a = labels == self.label_a
        mask_b = labels == self.label_b
        Xa = X[mask_a]
        Xb = X[mask_b]
        b_min = min(len(Xa), len(Xb))
        N = max(0, int(b_min * self.confuse_ratio))
        print(f'\nPrototype sample count N = {N}')
        center_a = Xa.mean(axis=0)
        center_b = Xb.mean(axis=0)
        dist_a = np.linalg.norm(Xa - center_a, axis=1)
        dist_b = np.linalg.norm(Xb - center_b, axis=1)
        idx_a = np.where(mask_a)[0]
        top_a = idx_a[np.argsort(dist_a)[:N // 2]]
        idx_b = np.where(mask_b)[0]
        top_b = idx_b[np.argsort(dist_b)[:N // 2]]
        boundary_idx = np.concatenate([top_a, top_b])
        print(f'Class {self.label_names[self.label_a]} Selected: {len(top_a)} ')
        print(f'Class {self.label_names[self.label_b]} Selected: {len(top_b)} ')
        print(f'Selected: {len(boundary_idx)} core samples')
        return boundary_idx

    def confuse_and_fix(self):
        X, labels = self.extract_graph_features()
        boundary_idx = self.find_prototype_samples(X, labels)
        n_samples = len(self.dataset.slices['y']) - 1
        self.info['label_gt'] = labels.tolist()
        self.info['label_noisy'] = labels.tolist()
        self.info['is_confused'] = [0] * n_samples
        self.info['is_fixed'] = [0] * n_samples
        print('\nApplying label swaps...')
        for idx in boundary_idx:
            self.info['is_confused'][idx] = 1
            if self.info['label_gt'][idx] == self.label_a:
                self.info['label_noisy'][idx] = self.label_b
            elif self.info['label_gt'][idx] == self.label_b:
                self.info['label_noisy'][idx] = self.label_a
        confused_indices = [i for i, is_conf in enumerate(self.info['is_confused']) if is_conf == 1]
        num_a_to_b = sum((1 for i in confused_indices if self.info['label_gt'][i] == self.label_a))
        num_b_to_a = sum((1 for i in confused_indices if self.info['label_gt'][i] == self.label_b))
        print(f'\nPoisoning summary:')
        print(f'{self.label_names[self.label_a]} -> {self.label_names[self.label_b]}: {num_a_to_b}')
        print(f'{self.label_names[self.label_b]} -> {self.label_names[self.label_a]}: {num_b_to_a}')
        print(f'Total corrupted examples: {len(confused_indices)}')
        print('\nRestoring selected labels...')
        num_fix = max(0, int(len(confused_indices) * self.fix_ratio))
        fix_indices = np.random.choice(confused_indices, size=num_fix, replace=False)
        for idx in fix_indices:
            self.info['is_fixed'][idx] = 1
            self.info['label_noisy'][idx] = self.info['label_gt'][idx]
        print(f'Restored examples: {len(fix_indices)}')
        return self.info

    def create_confused_data_and_slices(self):
        confused_data = copy.deepcopy(self.dataset._data)
        confused_slices = copy.deepcopy(self.dataset.slices)
        confused_data.y = torch.tensor(self.info['label_noisy'], dtype=torch.long)
        confused_data.label_gt = torch.tensor(self.info['label_gt'], dtype=torch.long)
        confused_data.is_confused = torch.tensor(self.info['is_confused'], dtype=torch.long)
        confused_data.is_fixed = torch.tensor(self.info['is_fixed'], dtype=torch.long)
        return (confused_data, confused_slices)

    def get_subset_indices(self):
        n_samples = len(self.info['label_gt'])
        all_indices = list(range(n_samples))
        other_indices = [i for i in all_indices if self.info['label_gt'][i] not in [self.label_a, self.label_b]]
        ab_clean_indices = [i for i in all_indices if self.info['label_gt'][i] in [self.label_a, self.label_b] and self.info['is_confused'][i] == 0]
        ab_unfixed_indices = [i for i in all_indices if self.info['label_gt'][i] in [self.label_a, self.label_b] and self.info['is_confused'][i] == 1 and (self.info['is_fixed'][i] == 0)]
        ab_fixed_indices = [i for i in all_indices if self.info['label_gt'][i] in [self.label_a, self.label_b] and self.info['is_fixed'][i] == 1]
        all_confused_indices = all_indices
        unfixed_indices = other_indices + ab_clean_indices + ab_unfixed_indices
        clean_indices = other_indices + ab_fixed_indices
        fixed_only_indices = ab_fixed_indices
        print('\n' + '=' * 60)
        print('Subset statistics:')
        print('=' * 60)
        print(f'1. All labels (with corruption): {len(all_confused_indices)} examples')
        print(f'   - Other classes: {len(other_indices)}')
        print(f'   - Unpoisoned pair examples: {len(ab_clean_indices)}')
        print(f'   - Poisoned pair examples: {len(ab_unfixed_indices)}')
        print(f'   - Restored pair examples: {len(ab_fixed_indices)}')
        print(f'\n2. Unrestored examples: {len(unfixed_indices)} examples')
        print(f'3. Clean examples: {len(clean_indices)} examples')
        print(f'4. Restored-only examples: {len(fixed_only_indices)} examples')
        print('=' * 60 + '\n')
        return {'all_confused': all_confused_indices, 'unfixed': unfixed_indices, 'clean': clean_indices, 'fixed_only': fixed_only_indices}

    def create_subset_data_slices(self, indices):
        full_data, full_slices = self.create_confused_data_and_slices()
        subset_data = copy.deepcopy(full_data)
        subset_slices = {}
        for key in full_slices.keys():
            if key in ['x', 'edge_index']:
                new_slice = [torch.tensor(0)]
                cumsum = 0
                for idx in indices:
                    start = full_slices[key][idx].item()
                    end = full_slices[key][idx + 1].item()
                    length = end - start
                    cumsum += length
                    new_slice.append(torch.tensor(cumsum))
                subset_slices[key] = torch.stack(new_slice)
            else:
                subset_slices[key] = torch.arange(len(indices) + 1)
        x_list = []
        for idx in indices:
            start = full_slices['x'][idx].item()
            end = full_slices['x'][idx + 1].item()
            x_list.append(full_data.x[start:end])
        subset_data.x = torch.cat(x_list, dim=0)
        edge_list = []
        node_offset = 0
        for idx in indices:
            start = full_slices['edge_index'][idx].item()
            end = full_slices['edge_index'][idx + 1].item()
            edges = full_data.edge_index[:, start:end].clone()
            edge_list.append(edges)
        subset_data.edge_index = torch.cat(edge_list, dim=1) if edge_list else torch.tensor([], dtype=torch.long)
        subset_data.y = full_data.y[indices]
        subset_data.label_gt = full_data.label_gt[indices]
        subset_data.is_confused = full_data.is_confused[indices]
        subset_data.is_fixed = full_data.is_fixed[indices]
        return (subset_data, subset_slices)

    def get_dataloaders(self, batch_size=32, shuffle=True, seed=42):
        subset_indices = self.get_subset_indices()
        loaders = {}
        generator = torch.Generator().manual_seed(seed)
        for name, indices in subset_indices.items():
            if len(indices) == 0:
                print(f'Warning: {name} Subset is empty!')
                loaders[name] = None
                continue
            subset_data, subset_slices = self.create_subset_data_slices(indices)
            graph_dataset = GraphDataset(subset_data, subset_slices)
            loaders[name] = DataLoader(graph_dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn1, worker_init_fn=seed_worker, generator=generator)
        return (loaders, subset_indices)

    def save_info(self, save_path='./confusion_info.csv'):
        df = pd.DataFrame(self.info)
        df['dataset_idx'] = range(len(df))
        df.to_csv(save_path, index=False)
        print(f'\nSaved poisoning metadata: {save_path}')

class GraphPairwiseRandomConfuser:

    def __init__(self, dataset, label_a, label_b, label_names, confuse_ratio, fix_ratio, seed, noise_mode='pairwise_random_bi', malicious_labels=None):
        self.dataset = dataset
        self.label_a = label_a
        self.label_b = label_b
        self.label_names = label_names
        self.confuse_ratio = confuse_ratio
        self.fix_ratio = fix_ratio
        self.seed = seed
        self.noise_mode = noise_mode
        if malicious_labels is None:
            malicious_labels = list(label_names.keys())
        self.malicious_labels = list(malicious_labels)
        if noise_mode in ('pairwise_random_bi', 'pairwise_random_other'):
            self.target_classes = [label_a, label_b]
        else:
            self.target_classes = list(self.malicious_labels)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.info = {'label_gt': [], 'label_noisy': [], 'is_confused': [], 'is_fixed': []}

    def extract_graph_features(self):
        all_features = []
        all_labels = []
        num_graphs = len(self.dataset.slices['y']) - 1
        for idx in range(num_graphs):
            start_x = self.dataset.slices['x'][idx].item()
            end_x = self.dataset.slices['x'][idx + 1].item()
            feat = self.dataset._data.x[start_x:end_x].mean(dim=0).cpu().numpy()
            all_features.append(feat)
            all_labels.append(self.dataset._data.y[idx].item())
        return (np.array(all_features), np.array(all_labels))

    def _random_pick_indices(self, idx_pool, n_pick, rng):
        if n_pick <= 0 or len(idx_pool) == 0:
            return np.array([], dtype=int)
        n_pick = min(n_pick, len(idx_pool))
        return rng.choice(idx_pool, size=n_pick, replace=False)

    def _sample_targets(self, src, n_pick, rng):
        if self.noise_mode == 'pairwise_random_bi':
            dst = self.label_b if src == self.label_a else self.label_a
            return np.full(n_pick, dst, dtype=int)
        if self.noise_mode == 'pairwise_random_other':
            others = [l for l in self.malicious_labels if l != src]
            if not others:
                dst = self.label_b if src == self.label_a else self.label_a
                return np.full(n_pick, dst, dtype=int)
            return rng.choice(others, size=n_pick, replace=True)
        if self.noise_mode == 'global_symmetric':
            others = [l for l in self.malicious_labels if l != src]
            if not others:
                return np.array([], dtype=int)
            return rng.choice(others, size=n_pick, replace=True)
        raise ValueError(f'Unknown noise_mode: {self.noise_mode}')

    def _compute_n_each(self, labels, c):
        n_c = int((labels == c).sum())
        if self.noise_mode in 'pairwise_random_bi':
            n_a = int((labels == self.label_a).sum())
            n_b = int((labels == self.label_b).sum())
            b_min = min(n_a, n_b)
            N_total = max(0, int(b_min * self.confuse_ratio))
            return N_total // 2
        else:
            return int(np.floor(n_c * self.confuse_ratio) // 2)

    def confuse_and_fix(self):
        _, labels = self.extract_graph_features()
        n_samples = len(labels)
        rng = np.random.default_rng(self.seed)
        print(f'\n[Random Noise Baseline] mode={self.noise_mode}, confuse_ratio={self.confuse_ratio}')
        confused_mask = np.zeros(n_samples, dtype=bool)
        noisy_labels = labels.copy()
        for c in self.target_classes:
            idx_c = np.where(labels == c)[0]
            n_each = self._compute_n_each(labels, c)
            if n_each <= 0:
                continue
            pick = self._random_pick_indices(idx_c, n_each, rng)
            if len(pick) == 0:
                continue
            targets = self._sample_targets(c, len(pick), rng)
            if len(targets) == 0:
                continue
            noisy_labels[pick] = targets
            confused_mask[pick] = True
            print(f'  [{self.label_names[c]}] class size={len(idx_c)}; flipped={len(pick)}')
        self.info['label_gt'] = labels.tolist()
        self.info['label_noisy'] = noisy_labels.tolist()
        self.info['is_confused'] = confused_mask.astype(int).tolist()
        self.info['is_fixed'] = [0] * n_samples
        n_confused = int(confused_mask.sum())
        print(f'\n[Random Noise Baseline] Total flipped examples: {n_confused}')
        if self.fix_ratio > 0 and n_confused > 0:
            confused_indices = np.where(confused_mask)[0]
            num_fix = max(0, int(n_confused * self.fix_ratio))
            fix_indices = np.random.choice(confused_indices, size=num_fix, replace=False)
            for idx in fix_indices:
                self.info['is_fixed'][idx] = 1
                self.info['label_noisy'][idx] = self.info['label_gt'][idx]
            print(f'[Random Noise Baseline] Restored examples: {len(fix_indices)}')
        return self.info
    create_confused_data_and_slices = GraphDataConfuser.create_confused_data_and_slices
    get_subset_indices = GraphDataConfuser.get_subset_indices
    create_subset_data_slices = GraphDataConfuser.create_subset_data_slices
    save_info = GraphDataConfuser.save_info

def find_prototype_samples(dataset, num_prototypes_per_class=5):
    class_features = {}
    class_indices = {}
    print('Extracting sample representations...')
    for idx, data in enumerate(dataset):
        label = data.y.item()
        graph_feature = data.x.mean(dim=0).cpu().numpy()
        if label not in class_features:
            class_features[label] = []
            class_indices[label] = []
        class_features[label].append(graph_feature)
        class_indices[label].append(idx)
    prototypes = {}
    print('\nSelecting class prototypes...')
    for class_id in sorted(class_features.keys()):
        features = np.array(class_features[class_id])
        indices = class_indices[class_id]
        centroid = features.mean(axis=0)
        distances = cdist(features, centroid.reshape(1, -1), metric='euclidean').flatten()
        k = min(num_prototypes_per_class, len(features))
        closest_indices = np.argsort(distances)[:k]
        prototypes[class_id] = [indices[i] for i in closest_indices]
        print(f'\nClass {class_id}:')
        print(f'  Total samples: {len(features)}')
        print(f'  Prototype count: {k}')
        print(f'  Prototype indices: {prototypes[class_id]}')
        print(f'  Distance to center: {distances[closest_indices].round(4)}')
    return prototypes

def visualize_prototypes(dataset, prototypes, save_path='prototypes_viz.png'):
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    print('\nCreating visualization...')
    all_features = []
    all_labels = []
    for data in dataset:
        all_features.append(data.x.mean(dim=0).cpu().numpy())
        all_labels.append(data.y.item())
    all_features = np.array(all_features)
    all_labels = np.array(all_labels)
    print('Computing t-SNE embedding...')
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    features_2d = tsne.fit_transform(all_features)
    centroids_2d = {}
    for class_id in np.unique(all_labels):
        class_mask = all_labels == class_id
        centroids_2d[class_id] = features_2d[class_mask].mean(axis=0)
    plt.figure(figsize=(14, 10))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=all_labels, alpha=0.4, s=30, cmap='tab10')
    for class_id, center in centroids_2d.items():
        plt.scatter(center[0], center[1], c='black', s=300, marker='X', edgecolors='white', linewidths=2, zorder=10)
        plt.text(center[0], center[1], f'C{class_id}', fontsize=12, ha='center', va='center', color='white', weight='bold')
    for class_id, proto_indices in prototypes.items():
        proto_features_2d = features_2d[proto_indices]
        plt.scatter(proto_features_2d[:, 0], proto_features_2d[:, 1], c=f'C{class_id}', s=400, marker='*', edgecolors='black', linewidths=2.5, label=f'Class {class_id} prototypes', zorder=5)
    plt.colorbar(scatter, label='Class Label')
    plt.legend(bbox_to_anchor=(1.15, 1), loc='upper left')
    plt.title('Prototype Samples Visualization\n(Black X = Class Center, Stars = Prototypes)', fontsize=14, weight='bold')
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'saved to: {save_path}')
    plt.close()

def filter_subset_indices(subset_indices, allowed_indices):
    allowed = set(allowed_indices)
    result = {}
    for name, indices in subset_indices.items():
        result[name] = [idx for idx in indices if idx in allowed]
    return result

def apply_confusion_and_save(cache_dir, confuse_ratio, fix_ratio, seed, attack_type='structured', noise_mode='pairwise_random_bi', dataset_name='CICIDS2017', num_classes=8, poison_validation=False):
    print(f'\nApplying {attack_type} poisoning (mode={noise_mode})')
    print(f'   Corruption ratio parameter: {confuse_ratio}, restored fraction: {fix_ratio}')

    class TempGraphDataset:

        def __init__(self, data, slices):
            self._data = data
            self.slices = slices
    if poison_validation:
        attack_checkpoint = torch.load(f'{cache_dir}/trainval_graph.pt', weights_only=False)
    else:
        attack_checkpoint = torch.load(f'{cache_dir}/train_graph.pt', weights_only=False)
    temp_dataset = TempGraphDataset(attack_checkpoint['data'], attack_checkpoint['slices'])
    if attack_type == 'structured':
        confuser = GraphDataConfuser(dataset=temp_dataset, label_a=label_a, label_b=label_b, label_names=label_names, confuse_ratio=confuse_ratio, fix_ratio=fix_ratio, seed=seed)
    elif attack_type == 'random':
        confuser = GraphPairwiseRandomConfuser(dataset=temp_dataset, label_a=label_a, label_b=label_b, label_names=label_names, confuse_ratio=confuse_ratio, fix_ratio=fix_ratio, seed=seed, noise_mode=noise_mode, malicious_labels=list(label_names.keys()))
    else:
        raise ValueError(f'Unknown attack_type: {attack_type}')
    info = confuser.confuse_and_fix()
    if poison_validation:
        split_info = torch.load(f'{cache_dir}/trainval_split.pt', weights_only=False)
        train_indices = split_info['train_indices']
        valid_indices = split_info['valid_indices']
        print('\nMITP restoring train/validation membership')
        print(f'Train: {len(train_indices)}')
        print(f'Validation: {len(valid_indices)}')
        valid_data, valid_slices = confuser.create_subset_data_slices(valid_indices)
        full_subset_indices = confuser.get_subset_indices()
        train_subset_indices = filter_subset_indices(full_subset_indices, train_indices)
        all_subsets = {}
        for subset_name in ['all_confused', 'unfixed', 'clean', 'fixed_only']:
            indices = train_subset_indices[subset_name]
            if len(indices) == 0:
                print(f'Warning: {subset_name} Subset is empty.')
                continue
            subset_data, subset_slices = confuser.create_subset_data_slices(indices)
            all_subsets[subset_name] = {'data': subset_data, 'slices': subset_slices, 'indices': indices}
            print(f'{subset_name}: {len(indices)} graphs')
    else:
        confused_data, confused_slices = confuser.create_confused_data_and_slices()
        confused_temp_dataset = TempGraphDataset(confused_data, confused_slices)
        subset_indices = confuser.get_subset_indices()
        all_subsets = {}
        for subset_name in ['all_confused', 'unfixed', 'clean', 'fixed_only']:
            indices = subset_indices[subset_name]
            if len(indices) == 0:
                print(f'   Warning: {subset_name} Subset is empty.')
                continue
            subset_data, subset_slices = confuser.create_subset_data_slices(indices)
            all_subsets[subset_name] = {'data': subset_data, 'slices': subset_slices, 'indices': indices}
            print(f'    {subset_name}: {len(indices)} graphs')
    torch.save(all_subsets, f'/tmp/confused_train_subsets_{dataset_name}_{num_classes}_class.pt', _use_new_zipfile_serialization=True)
    test_checkpoint = torch.load(f'{cache_dir}/test_graph.pt', weights_only=False)
    if poison_validation:
        torch.save({'valid_data': valid_data, 'valid_slices': valid_slices, 'test_data': test_checkpoint['data'], 'test_slices': test_checkpoint['slices']}, f'/tmp/eval_datasets_{dataset_name}_{num_classes}_class.pt', _use_new_zipfile_serialization=True)
    else:
        valid_checkpoint = torch.load(f'{cache_dir}/valid_graph.pt', weights_only=False)
        torch.save({'valid_data': valid_checkpoint['data'], 'valid_slices': valid_checkpoint['slices'], 'test_data': test_checkpoint['data'], 'test_slices': test_checkpoint['slices']}, f'/tmp/eval_datasets_{dataset_name}_{num_classes}_class.pt', _use_new_zipfile_serialization=True)
    print(f'    Saved graph subsets and evaluation data')

class DDPGlobalBatchSampler:

    def __init__(self, dataset, local_batch_size, num_replicas, seed=0, shuffle=True, drop_last=False):
        self.dataset = dataset
        self.local_batch_size = int(local_batch_size)
        self.num_replicas = int(num_replicas)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        if self.local_batch_size <= 0:
            raise ValueError('local_batch_size must > 0')
        if self.num_replicas <= 0:
            raise ValueError('num_replicas must > 0')
        n = len(self.dataset)
        if self.drop_last and n % self.num_replicas != 0:
            self.num_samples = math.ceil((n - self.num_replicas) / self.num_replicas)
        else:
            self.num_samples = math.ceil(n / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _distributed_indices(self):
        n = len(self.dataset)
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(n, generator=g).tolist()
        else:
            indices = list(range(n))
        if not self.drop_last:
            padding_size = self.total_size - len(indices)
            if padding_size > 0:
                if padding_size <= len(indices):
                    indices += indices[:padding_size]
                else:
                    indices += (indices * math.ceil(padding_size / len(indices)))[:padding_size]
        else:
            indices = indices[:self.total_size]
        assert len(indices) == self.total_size
        return [indices[r:self.total_size:self.num_replicas] for r in range(self.num_replicas)]

    def __iter__(self):
        rank_indices = self._distributed_indices()
        n_steps = len(self)
        for step in range(n_steps):
            begin = step * self.local_batch_size
            end = begin + self.local_batch_size
            global_batch = []
            for r in range(self.num_replicas):
                global_batch.extend(rank_indices[r][begin:end])
            if global_batch:
                yield global_batch

    def __len__(self):
        if self.num_samples == 0:
            return 0
        if self.drop_last:
            return self.num_samples // self.local_batch_size
        return math.ceil(self.num_samples / self.local_batch_size)

def collate_rankwise_global_batch(batch, num_replicas):
    if len(batch) % num_replicas != 0:
        raise RuntimeError(f'Global batch {len(batch)}  {num_replicas}  reference ranks')
    local_n = len(batch) // num_replicas
    return [collate_fn1(batch[i:i + local_n]) for i in range(0, len(batch), local_n)]

def sample_original_search_space(trial):
    lr = trial.suggest_float('learning_rate', 1e-06, 0.1, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-08, 0.1, log=True)
    num_epoch = trial.suggest_int('num_epoch', 1, 50)
    patience = trial.suggest_int('patience', 1, num_epoch)
    bs_power = trial.suggest_int('bs_power', 5, 14)
    return {'lr': lr, 'weight_decay': weight_decay, 'num_epoch': num_epoch, 'patience': patience, 'batch_size': 2 ** bs_power, 'bs_power': bs_power, 'confuse_ratio': None, 'fix_ratio': fix_ratio}

def train_one_trial_single_gpu(gpu_id, trial_number, trial_params, train_dataset, valid_dataset, result_dir, loader_workers, reference_world_size, train_batch_mode):
    device = torch.device(f'cuda:{gpu_id}')
    torch.cuda.set_device(device)
    seed_everything(seed)
    batch_size = int(trial_params['batch_size'])
    global_sampler = DDPGlobalBatchSampler(train_dataset, local_batch_size=batch_size, num_replicas=reference_world_size, seed=seed, shuffle=True, drop_last=False)
    train_collate = partial(collate_rankwise_global_batch, num_replicas=reference_world_size) if train_batch_mode == 'rankwise' else collate_fn1
    loader_kwargs = dict(num_workers=loader_workers, pin_memory=True, collate_fn=collate_fn1)
    if loader_workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2, worker_init_fn=seed_worker)
    train_kwargs = {**loader_kwargs, 'collate_fn': train_collate}
    train_loader = DataLoader(train_dataset, batch_sampler=global_sampler, **train_kwargs)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size * 2, shuffle=False, **loader_kwargs)
    model = create_model(num_classes=num_classes).to(device)
    runner = GraphTokenSingleGPUClass(train_loader, valid_loader, model, device, trial_params['lr'], trial_params['weight_decay'], ddp_local_batch_size=batch_size, train_batch_mode=train_batch_mode)
    best_val_acc = -1.0
    best_val_loss = float('inf')
    early_stop_counter = 0
    best_model_path = os.path.join(result_dir, f'trial_{trial_number}.pth')
    if os.path.exists(best_model_path):
        os.remove(best_model_path)
    epochs_ran = 0
    for epoch in range(trial_params['num_epoch']):
        runner.train(epoch)
        val_acc, val_loss = runner.predict()
        if not np.isfinite(val_loss):
            raise RuntimeError(f'Trial {trial_number} epoch {epoch}: validation loss is {val_loss}')
        best_val_loss = min(best_val_loss, val_loss)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            early_stop_counter = 0
            runner.save_model(best_model_path)
        else:
            early_stop_counter += 1
        epochs_ran = epoch + 1
        print(f"[Trial {trial_number} / GPU {gpu_id}] Epoch {epoch}: val_acc={val_acc:.4f}, val_loss={val_loss:.6f}, best_acc={best_val_acc:.4f}, best_loss={best_val_loss:.6f}, early_stop={early_stop_counter}/{trial_params['patience']}", flush=True)
        if early_stop_counter >= trial_params['patience']:
            break
    result = {'best_val_loss': float(best_val_loss), 'best_val_acc': float(best_val_acc), 'epochs_ran': int(epochs_ran), 'checkpoint': best_model_path if os.path.exists(best_model_path) else None}
    del runner, model, train_loader, valid_loader
    gc.collect()
    torch.cuda.empty_cache()
    return result

def gpu_trial_worker(gpu_id, task_queue, result_queue, train_path, eval_path, result_dir, loader_workers, reference_world_size, train_batch_mode):
    try:
        torch.cuda.set_device(gpu_id)
        train_checkpoint = torch.load(train_path, map_location='cpu', weights_only=False)
        eval_checkpoint = torch.load(eval_path, map_location='cpu', weights_only=False)
        train_info = train_checkpoint['all_confused']
        train_dataset = GraphDataset(train_info['data'], train_info['slices'])
        valid_dataset = GraphDataset(eval_checkpoint['valid_data'], eval_checkpoint['valid_slices'])
        if len(train_dataset) == 0 or len(valid_dataset) == 0:
            raise RuntimeError('poisoned train/validation dataset is empty')
        print(f'[GPU {gpu_id}] ready: train={len(train_dataset)}, valid={len(valid_dataset)}', flush=True)
    except Exception:
        result_queue.put({'gpu': gpu_id, 'type': 'startup_error', 'error': traceback.format_exc()})
        return
    while True:
        task = task_queue.get()
        if task is None:
            break
        trial_number, trial_params = task
        log_dir = os.path.join(result_dir, 'trial_logs')
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f'trial_{trial_number}.log')
        try:
            with open(log_path, 'w', encoding='utf-8', buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                print(f'[GPU {gpu_id}] Trial {trial_number} parameters: {trial_params}', flush=True)
                result = train_one_trial_single_gpu(gpu_id, trial_number, trial_params, train_dataset, valid_dataset, result_dir, loader_workers, reference_world_size, train_batch_mode)
            result_queue.put({'gpu': gpu_id, 'type': 'trial_done', 'trial_number': trial_number, 'ok': True, 'result': result, 'log_path': log_path})
        except Exception:
            error = traceback.format_exc()
            with open(log_path, 'a', encoding='utf-8') as log:
                log.write(error + '\n')
            print(f'[GPU {gpu_id}] Trial {trial_number} failed; see {log_path}: {error[-350:]}', flush=True)
            result_queue.put({'gpu': gpu_id, 'type': 'trial_done', 'trial_number': trial_number, 'ok': False, 'error': error, 'log_path': log_path})
            gc.collect()
            torch.cuda.empty_cache()
    print(f'[GPU {gpu_id}] finished', flush=True)

def parse_gpu_ids(text):
    all_visible = torch.cuda.device_count()
    gpu_ids = list(range(all_visible)) if text is None else [int(v.strip()) for v in text.split(',') if v.strip()]
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f'Invalid GPU IDs: {gpu_ids}')
    for gpu_id in gpu_ids:
        if gpu_id < 0 or gpu_id >= all_visible:
            raise ValueError(f'GPU {gpu_id} not visible; available IDs are 0..{all_visible - 1}')
    return gpu_ids

def run_parallel_trials(study, n_trials_new, gpu_ids, train_path, eval_path, result_dir, loader_workers, reference_world_size, train_batch_mode):
    ctx = mp.get_context('spawn')
    result_queue = ctx.Queue()
    task_queues = {gpu: ctx.Queue(maxsize=1) for gpu in gpu_ids}
    processes = {}
    available = set()
    active = {}
    trials_dispatched = 0
    trials_finished = 0
    failures = []
    for gpu in gpu_ids:
        p = ctx.Process(target=gpu_trial_worker, args=(gpu, task_queues[gpu], result_queue, train_path, eval_path, result_dir, loader_workers, reference_world_size, train_batch_mode))
        p.start()
        processes[gpu] = p
        available.add(gpu)
    try:
        while trials_finished < n_trials_new:
            for gpu in sorted(list(available)):
                if trials_dispatched >= n_trials_new:
                    break
                if not processes[gpu].is_alive():
                    available.discard(gpu)
                    continue
                trial = study.ask()
                params = sample_original_search_space(trial)
                trial.set_user_attr('gpu_id', gpu)
                trial.set_user_attr('poison_validation', poison_validation)
                task_queues[gpu].put((trial.number, params))
                active[gpu] = (trial, params)
                available.remove(gpu)
                trials_dispatched += 1
                print(f"[Optuna] Trial {trial.number} -> GPU {gpu}: lr={params['lr']:.3g}, wd={params['weight_decay']:.3g}, epochs={params['num_epoch']}, patience={params['patience']}, batch={params['batch_size']}", flush=True)
            if not active:
                raise RuntimeError('No live GPU worker to run remaining trials')
            try:
                msg = result_queue.get(timeout=5)
            except queue.Empty:
                msg = None
            if msg is not None:
                gpu = msg['gpu']
                if msg['type'] == 'startup_error':
                    print(f"[GPU {gpu}] Startup failed:\n{msg['error']}", flush=True)
                    failures.append((None, gpu, msg['error']))
                elif msg['type'] == 'trial_done':
                    current = active.pop(gpu, None)
                    if current is None:
                        print(f'Warning: unexpected completed trial from GPU {gpu}', flush=True)
                    else:
                        trial, params = current
                        if msg['trial_number'] != trial.number:
                            raise RuntimeError(f"Trial mismatch on GPU {gpu}: {msg['trial_number']} != {trial.number}")
                        if msg['ok']:
                            r = msg['result']
                            trial.set_user_attr('best_val_acc', r['best_val_acc'])
                            trial.set_user_attr('epochs_ran', r['epochs_ran'])
                            trial.set_user_attr('checkpoint', r['checkpoint'])
                            study.tell(trial, r['best_val_loss'])
                            print(f"[Optuna] Trial {trial.number} done on GPU {gpu}: best_val_loss={r['best_val_loss']:.6f}, best_val_acc={r['best_val_acc']:.4f}", flush=True)
                        else:
                            trial.set_user_attr('error', msg['error'][-1000:])
                            study.tell(trial, state=optuna.trial.TrialState.FAIL)
                            failures.append((trial.number, gpu, msg['error']))
                            print(f"[Optuna] Trial {trial.number} FAILED on GPU {gpu}; log={msg['log_path']}", flush=True)
                        trials_finished += 1
                        if processes[gpu].is_alive():
                            available.add(gpu)
            for gpu, p in processes.items():
                if not p.is_alive():
                    available.discard(gpu)
                    if gpu in active:
                        trial, _ = active.pop(gpu)
                        study.tell(trial, state=optuna.trial.TrialState.FAIL)
                        failures.append((trial.number, gpu, f'Worker exited with code {p.exitcode}'))
                        trials_finished += 1
                        print(f'[Optuna] Trial {trial.number} failed: GPU {gpu} worker exit {p.exitcode}', flush=True)
            if trials_dispatched < n_trials_new and (not any((p.is_alive() for p in processes.values()))):
                raise RuntimeError('All GPU workers exited before all trials were dispatched')
    finally:
        for gpu, p in processes.items():
            if p.is_alive():
                try:
                    task_queues[gpu].put_nowait(None)
                except queue.Full:
                    pass
        for p in processes.values():
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        for q in task_queues.values():
            q.close()
        result_queue.close()
    return failures

def main(args):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    ratio_tag = str(args.confuse_ratio).replace('.', 'p')
    study_name = f'train_optuna_{label_a}_{label_b}_rho_{ratio_tag}'
    result_dir = os.path.abspath(args.result_dir or RESULT_DIR)
    os.makedirs(result_dir, exist_ok=True)
    gpu_ids = parse_gpu_ids(args.gpu_ids) if not args.dry_run else [int(v) for v in args.gpu_ids.split(',')] if args.gpu_ids else []
    print(f'[White-box Optuna] dataset={dataset_name}/{num_classes}class, pair={label_a}<->{label_b}, rho_input={args.confuse_ratio}, poison_validation={poison_validation}, seed={seed}, GPU={gpu_ids}', flush=True)
    print(f'Search: lr[1e-6,1e-1], wd[1e-8,1e-1], num_epoch[1,50], patience[1,num_epoch], bs_power[5,14]; trials={args.n_trials}', flush=True)
    print(f'Batch: 2**bs_power per reference rank, global batch = batch * {args.reference_world_size}, mode={args.train_batch_mode}', flush=True)
    print(f'Output: {result_dir}', flush=True)
    if args.dry_run:
        return
    seed_everything(seed)
    db_file = os.path.join(result_dir, f'{study_name}.db')
    meta_path = os.path.join(result_dir, f'{study_name}_meta.json')
    meta = {'dataset_name': dataset_name, 'num_classes': num_classes, 'label_a': label_a, 'label_b': label_b, 'seed': seed, 'confuse_ratio': args.confuse_ratio, 'fix_ratio': fix_ratio, 'poison_validation': poison_validation, 'study_name': study_name, 'objective': 'min_best_epoch_val_loss', 'checkpoint_selection': 'best_epoch_val_accuracy', 'batch_size': '2**bs_power per reference rank', 'reference_world_size': args.reference_world_size, 'train_batch_mode': args.train_batch_mode}
    if args.resume and os.path.exists(meta_path):
        with open(meta_path, encoding='utf-8') as f:
            prior_meta = json.load(f)
        for key in ['dataset_name', 'num_classes', 'label_a', 'label_b', 'seed', 'confuse_ratio', 'fix_ratio', 'poison_validation', 'reference_world_size', 'train_batch_mode']:
            if prior_meta.get(key) != meta[key]:
                raise RuntimeError(f'Resume experiment mismatch: {key} {prior_meta.get(key)} != {meta[key]}')
    if not args.resume:
        if os.path.exists(db_file):
            os.remove(db_file)
        for entry in os.listdir(result_dir):
            if entry.startswith('trial_') and entry.endswith('.pth'):
                os.remove(os.path.join(result_dir, entry))
        best_model_path = os.path.join(result_dir, 'best_model.pth')
        if os.path.exists(best_model_path):
            os.remove(best_model_path)
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    storage_path = 'sqlite:///' + db_file
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed), study_name=study_name, storage=storage_path, direction='minimize', load_if_exists=args.resume, pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2))
    if args.resume:
        stale = [t.number for t in study.trials if t.state == optuna.trial.TrialState.RUNNING]
        for trial_number in stale:
            study.tell(trial_number, state=optuna.trial.TrialState.FAIL)
        if stale:
            print(f'[Resume] Marked {len(stale)} interrupted RUNNING trials as FAIL: {stale}', flush=True)
    already = len(study.trials)
    n_trials_new = max(0, args.n_trials - already)
    if n_trials_new:
        print('[Step 1] Build original Train / Valid / Test graph cache', flush=True)
        cache_dir = prepare_graph_datasets_once(seed=seed, num_counts=num_counts, force_reprocess=not args.reuse_graph_cache and (not args.resume), dataset_name=dataset_name, num_classes=num_classes, poison_validation=poison_validation, input_csv=args.input_csv)
        print('[Step 2] Original white-box prototype poisoning: structured, fixed seed', flush=True)
        apply_confusion_and_save(cache_dir=cache_dir, confuse_ratio=args.confuse_ratio, fix_ratio=fix_ratio, seed=seed, attack_type='structured', dataset_name=dataset_name, num_classes=num_classes, poison_validation=poison_validation)
        input_train = f'/tmp/confused_train_subsets_{dataset_name}_{num_classes}_class.pt'
        input_eval = f'/tmp/eval_datasets_{dataset_name}_{num_classes}_class.pt'
        data_dir = os.path.join(result_dir, f'_trial_data_{study_name}')
        os.makedirs(data_dir, exist_ok=True)
        train_path = os.path.join(data_dir, 'train_subsets.pt')
        eval_path = os.path.join(data_dir, 'eval_datasets.pt')
        shutil.move(input_train, train_path)
        shutil.move(input_eval, eval_path)
        print(f'[Step 3] {len(gpu_ids)} GPUs relay {n_trials_new} independent Optuna trials', flush=True)
        failures = run_parallel_trials(study, n_trials_new, gpu_ids, train_path, eval_path, result_dir, args.loader_workers, args.reference_world_size, args.train_batch_mode)
        if failures:
            fail_path = os.path.join(result_dir, 'failed_trials.txt')
            with open(fail_path, 'w', encoding='utf-8') as f:
                for n, g, e in failures:
                    f.write(f'Trial={n}, GPU={g}\n{e}\n')
            print(f'{len(failures)} failures, details: {fail_path}', flush=True)
        if not args.keep_trial_data:
            for p in [train_path, eval_path]:
                if os.path.exists(p):
                    os.remove(p)
            try:
                os.rmdir(data_dir)
            except OSError:
                pass
    else:
        print(f'Already have {already} trials; requested total={args.n_trials}, no new trials', flush=True)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        print('No COMPLETE trials: no best model or best parameters exported.', flush=True)
        return
    best_trial = study.best_trial
    print(f'\nBest hyperparameters: {best_trial.params}')
    print(f'Best validation loss: {best_trial.value:.6f}')
    best_model_path = os.path.join(result_dir, 'best_model.pth')
    trial_model_path = os.path.join(result_dir, f'trial_{best_trial.number}.pth')
    if os.path.exists(trial_model_path):
        shutil.copy2(trial_model_path, best_model_path)
        print(f'Saved best checkpoint: {best_model_path}')
    else:
        print(f'Warning: trial {best_trial.number} has no checkpoint (val accuracy never exceeded 0).')
    best_params = {**best_trial.params, 'best_loss': best_trial.value, 'timestamp': timestamp, 'dataset_name': dataset_name, 'num_classes': num_classes, 'label_a': label_a, 'label_b': label_b, 'confuse_ratio': args.confuse_ratio, 'fix_ratio': fix_ratio, 'poison_validation': poison_validation, 'seed': seed, 'trial_number': best_trial.number, 'reference_world_size': args.reference_world_size, 'train_batch_mode': args.train_batch_mode}
    with open(os.path.join(result_dir, f'best_params_{timestamp}.json'), 'w', encoding='utf-8') as f:
        json.dump(best_params, f, indent=2, ensure_ascii=False)
    with open(os.path.join(result_dir, 'best_params.json'), 'w', encoding='utf-8') as f:
        json.dump(best_params, f, indent=2, ensure_ascii=False)
    try:
        study.trials_dataframe(attrs=('number', 'value', 'params', 'state', 'user_attrs')).to_csv(os.path.join(result_dir, f'all_trials_{timestamp}.csv'), index=False)
    except Exception as exc:
        print(f'CSV export warning: {exc}', flush=True)
    if args.plot:
        try:
            fig = optuna.visualization.plot_parallel_coordinate(study, params=['learning_rate', 'weight_decay', 'num_epoch', 'patience', 'bs_power'])
            plot_path = os.path.join(result_dir, f'parallel_coordinate_{timestamp}.html')
            fig.write_html(plot_path)
            print(f'Optuna visualization: {plot_path}')
        except Exception as exc:
            print(f'Visualization failed: {exc}')

def build_parser():
    parser = argparse.ArgumentParser(description='Original white-box Train Optuna: 1 GPU per trial, GPU relay scheduler')
    parser.add_argument('--confuse_ratio', type=float, required=True)
    parser.add_argument('--input-csv', type=Path, required=True, help='Sampled per-flow feature CSV (not the summary CSV)')
    parser.add_argument('--n_trials', type=int, default=NUM_TRIALS, help='Target TOTAL trials, including resume')
    parser.add_argument('--gpu_ids', type=str, default=None, help='Visible GPU indices, e.g. 0,1,2,3,4; default: all')
    parser.add_argument('--loader_workers', type=int, default=2, help='DataLoader CPU worker processes per GPU')
    parser.add_argument('--reference_world_size', type=int, default=5, help='Original DDP GPU count; aligns with paired white-box final train')
    parser.add_argument('--train_batch_mode', choices=['merged', 'rankwise'], default='merged', help='Same as paired final train script')
    parser.add_argument('--result_dir', type=str, default=None, help='Defaults to original RESULT_DIR constant')
    parser.add_argument('--resume', action='store_true', help='Reuse existing study; --n_trials means total desired trials')
    parser.add_argument('--reuse_graph_cache', action='store_true', help='Avoid force_reprocess=True on first run')
    parser.add_argument('--keep_trial_data', action='store_true', help='Keep poisoned train/validation .pt files after tuning')
    parser.add_argument('--plot', action='store_true', help='Write Optuna Plotly visualization HTML after search')
    parser.add_argument('--dry_run', action='store_true', help='Print original experiment config, no training')
    return parser
if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    args = build_parser().parse_args()
    if args.n_trials < 1 or args.loader_workers < 0 or args.reference_world_size < 1:
        raise ValueError('Invalid trial count, DataLoader workers, or reference world size')
    main(args)
