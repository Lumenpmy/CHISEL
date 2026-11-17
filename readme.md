# Corrective Unlearning against Manifold-Intrusive Traffic Poisoning

## 1. Environment

- OS: Ubuntu 22.04.5 LTS
- GPU: 5 × NVIDIA GeForce RTX 4090 (24 GB)
- NVIDIA Driver: 570.133.07
- PyTorch: 2.6.0+cu124
- CUDA (PyTorch): 12.4
- cuDNN: 9.1.0

Install the dependencies using Conda:

```bash
conda env create -f environment.yml -n chisel
conda activate chisel
```

Additional environment details are provided in `ubuntu_info.txt`, `gpu_info.txt`, and `torch_info.txt`. The installed Python package versions are also recorded in `requirements.txt`.

## 2. PCAP Feature Extraction

**Since the raw PCAP files are too large to include in this repository, we provide preprocessed and sampled feature CSV files for both datasets:**

- `01_feature_extract/CICIDS2017_features_sampled_N9_K2000.csv`
- `01_feature_extract/CICIDS2018_features_sampled_N10_K2000.csv`

These files can be used directly for the experiments without downloading the raw PCAPs. The preprocessing steps below are optional.

Traffic captures should be organized by class, with each class stored in a separate directory:

```text
data/CICIDS2018/
├── Benign/
│   ├── flow_001.pcap
│   └── flow_002.pcap
├── DoS-Hulk/
│   ├── flow_003.pcap
│   └── flow_004.pcapng
├── DoS-GoldenEye/
│   └── flow_005.cap
└── DDOS-HOIC/
    └── flow_006.pcap
```

For each PCAP, we extract the directions, packet sizes, and payloads of up to 100 IPv4 TCP/UDP packets. Packet direction is determined relative to the source IP of the first IPv4 packet, while packet size is taken from the IP length field. Each payload is truncated to 200 bytes and encoded in hexadecimal. We also derive `packet_size_with_dir`, assigning positive packet lengths to direction `1` and negative lengths to direction `0` for gray- and black-box poisoning. The extracted features, packet count, and traffic label are stored in a CSV file.

```bash
python 01_feature_extract/extract_pcap_features.py \
  --input-dir ./data/CICIDS2018 \
  --output-csv ./01_feature_extract/CICIDS2018_features.csv
```

Class names in the feature CSV are mapped to the following integer IDs (the classifier internally uses zero-based targets):

| CICIDS2018 ID | Class | CICIDS2017 ID | Class |
|---:|---|---:|---|
| 1 | Botnet | 1 | DoS-Hulk |
| 2 | BruteForce-SSH | 2 | DoS-GoldenEye |
| 3 | DDoS-HOIC | 3 | DoS-Slowloris |
| 4 | DDoS-LOIC-HTTP | 4 | DoS-SlowHTTPTest |
| 5 | DoS-GoldenEye | 5 | FTP-Patator |
| 6 | DoS-Hulk | 6 | SSH-Patator |
| 7 | DoS-SlowHTTPTest | 7 | Web-Attack |
| 8 | DoS-Slowloris | 8 | Benign |
| 9 | Benign | — | — |

## 3. Burst Graph Construction

### Burst Graph Representation

We represent each traffic flow as an undirected graph, where packets serve as nodes and bursts capture consecutive packets traveling in the same direction. Consecutive packets within a burst are connected, and all packets in adjacent bursts are connected to represent the interactions between traffic directions.

Each node has 13 features computed from packet length and the statistics of its own, preceding, and following bursts: signed packet length; the three burst packet counts; the ratios of adjacent burst counts to the current count; the three burst byte totals; the packet's share of its burst bytes; average bytes per packet in the current burst; and the current-to-adjacent burst byte ratios.

The graph construction is implemented in `02_poisoning/NewGraphDataset.py` and `02_poisoning/graph_preparation.py`. Clean graph caches are stored in `cached_graph_datasets_CICIDS2018_9class/` for the CICIDS2018 example, with processed graphs under `graph/`.

### Flow Filtering and Sampling

Since burst graphs are intended to capture bidirectional packet interactions, we exclude flows with fewer than five packets or without a direction change within the first `node_counts` packets. We use `node_counts=9` for CICIDS2017 and `node_counts=10` for CICIDS2018. After filtering, we randomly sample up to 2,000 valid flows per class without replacement, using seed 42.

To regenerate the sampled CSV from an extracted feature file (optional), run:

```bash
python 01_feature_extract/filter_sample_flows.py \
  --input-csv ./01_feature_extract/CICIDS2018_features.csv \
  --output-dir ./01_feature_extract \
  --node-counts 10 \
  --max-per-class 2000 \
  --seed 42
```

This step can produce `CICIDS2018_features_filtered_N10.csv`, `CICIDS2018_features_sampled_N10_K2000.csv`, and `CICIDS2018_features_summary_N10_K2000.csv`. The sampled file needed for the experiments is already provided in this repository.

## 4. Model Architecture

The victim model consists of two GraphSAGE layers, followed by global max and mean pooling, a two-layer MLP, and a linear classifier. Each graph layer concatenates a node's features with the sum of its neighboring features, followed by a linear projection and GELU activation. The two layers map the 13-dimensional node features to 128 and then 64 dimensions, with dropout (0.025) between them.

Max and mean pooling are concatenated to obtain a 128-dimensional graph representation. This is passed through a two-layer MLP (256 and 128 hidden units, with ReLU and dropout of 0.025), followed by a linear classifier. The classifier outputs eight classes for CICIDS2017 and nine for CICIDS2018. Pooling includes padded positions, as in the training implementation.

The model is implemented in `02_poisoning/network.py`.

## 5. Poisoning Experiments

We first establish a fixed stratified 8:1:1 train/validation/test split (seed 42) to enable consistent comparisons between clean- and poisoned-validation settings. When `POISON_VALIDATION=True`, poisoning is applied to the combined training and validation set, after which samples are reassigned to their original partitions using the saved split indices. The test set remains clean, and node-feature normalization statistics are computed from the training data and applied unchanged to validation and test data. Unless otherwise specified, all subsequent experiments use poisoned validation data.

### Attacker Knowledge

We consider three attacker knowledge settings. They differ in the information available for selecting traffic flows to poison; in every setting, the attacker changes labels rather than packet contents or graph structure.

| Setting | Information used for sample selection |
|---|---|
| ****White-box**** | Constructed burst graphs and their node features. Feature-based strategies operate on mean-pooled node features, and Early-Dominant uses the victim's GraphSAGE architecture. |
| ****Gray-box**** | Signed packet-length sequences (`packet_size_with_dir`), without access to the constructed graph representation or victim architecture. |
| ****Black-box**** | Signed packet-length sequences and the first eight payload bytes of each packet, without access to the constructed graph representation or victim architecture. |

For gray- and black-box attacks, selected traffic records are matched to the corresponding graphs for victim training. The black-box setting uses additional raw payload information, but neither setting relies on the victim's graph representation. The runnable workflow below reproduces the white-box MITP example.

### Poisoning Strategies

Our CICIDS2018 experiments target DoS-Slowloris and Benign (classes 8 and 9). MITP, Boundary, Density, Early-Dominant, and Pairwise-Random-Bi change the labels of `floor(min(n_a, n_b) * confuse_ratio / 2)` samples from each target class, where `n_a` and `n_b` are the available class sizes. Pairwise-Random-Other instead selects `floor(n_c * confuse_ratio / 2)` samples from each target class `c`; Global-Symmetric applies that same per-class budget to all classes. With `--confuse_ratio 1.6`, the nominal poisoning rate is 80%.

| Strategy | Sample selection and label changes |
|---|---|
| ****MITP (Prototype)**** | Select the most central samples in each target class by Euclidean distance to its centroid, then exchange the two labels. |
| ****Boundary**** | Select samples with the smallest absolute difference between their distances to the two class centroids, then exchange the labels. |
| ****Density**** | Select samples with the highest Gaussian similarity density among their 10 nearest same-class neighbors, then exchange the labels. |
| ****Early-Dominant**** | Rank samples by the mean per-sample parameter-gradient norm over three early training epochs, then exchange the labels. White-box uses the victim architecture; gray- and black-box use a surrogate MLP trained on their respective traffic features. |
| ****Pairwise-Random-Bi**** | Randomly select the same number of samples per target class as MITP, then exchange their labels. |
| ****Pairwise-Random-Other**** | Randomly select samples from the two target classes and assign each a uniformly sampled label different from its original class. |
| ****Global-Symmetric**** | Randomly select samples across all classes, including Benign, and assign each a uniformly sampled label different from its original class. |

### Hyperparameter Search

To simulate a defender unaware of label poisoning, we perform hyperparameter optimization on MITP-poisoned training and validation sets. For each poisoning ratio, Optuna evaluates 50 trials across five RTX 4090 GPUs (one GPU per trial).

The search covers learning rate `1e-6`–`1e-1`, weight decay `1e-8`–`1e-1`, maximum epochs 1–50, early-stopping patience, and local-batch exponent 5–14 (`batch_size = 2**bs_power`). Optuna minimizes the lowest mean validation cross-entropy reached during each trial; the checkpoint within a trial is selected by validation accuracy.

```bash
python 02_poisoning/tune_victim.py \
  --input-csv ./01_feature_extract/CICIDS2018_features_sampled_N10_K2000.csv \
  --confuse_ratio 1.6 --n_trials 50 \
  --gpu_ids 0,1,2,3,4 --reference_world_size 5 \
  --train_batch_mode merged \
  --keep_trial_data \
  --result_dir ./optuna_results/CICIDS2018/9class/8_9/rho_1p60
```

The best checkpoint and its hyperparameters are saved as `best_model.pth` and `best_params.json` in the specified `optuna_results/` directory. The `--keep_trial_data` flag retains the poisoned train and evaluation graph bundles for HSH.

Selected hyperparameters for the evaluated poisoning ratios are also provided in `02_poisoning/poison_config.py` (`TRAIN_CONFIGS`). Repeating the stochastic Optuna search may produce slightly different hyperparameters; `best_params.json` records the configuration selected in the current run.

### Evaluation of the Poisoned Victim

Evaluate the Optuna-selected victim on the clean test set (CICIDS2018, DoS-Slowloris ↔ Benign, nominal poisoning ratio 80%):

```bash
python 02_poisoning/evaluate_best_victim.py \
  --result-dir ./optuna_results/CICIDS2018/9class/8_9/rho_1p60 \
  --device cuda:0
```

The script loads `best_model.pth` and writes `optuna_results/CICIDS2018/9class/8_9/rho_1p60/best_model_test_metrics.json`. It includes overall accuracy (`test_acc`), attacked-class macro accuracy (`test_corr_acc`), remaining-class macro accuracy (`test_retain_acc`), micro-F1, FPR, directional ASR (M→B and B→M), per-class metrics, and the confusion matrix.

## 6. HSH Poisoned Sample Identification and Label Correction

Run HSH on the trained MITP victim to identify poisoned samples and correct their labels. HSH randomly audits 1.5% of training samples per observed class (at least five), identifies the attacked class pair from bidirectional label mismatches, and builds class prototypes from verified-clean training samples. Label correction relies solely on the nearest prototypes in the first GraphSAGE layer. Validation samples use the training-derived prototypes without additional auditing.

```bash
python 03_Poison_Identification/HSH.py \
  --dataset CICIDS2018 --num_classes 9 \
  --confuse_ratio 1.6 \
  --optuna-dir ./optuna_results/CICIDS2018/9class/8_9/rho_1p60 \
  --input-csv ./01_feature_extract/CICIDS2018_features_sampled_N10_K2000.csv \
  --device cuda:0 \
  --batch-size 1024 \
  --sampling-ratio 0.015
```

We report two variants of HSH identification and label correction:

- **Raw HSH:** Applies Layer1 prototype-based identification and label correction without incorporating individual audit outcomes into the predictions.
- **Audit-Fused HSH:** Incorporates the audit outcomes by excluding verified-clean samples from the identified poisoned set and including verified-poisoned samples that HSH may have missed. Verified labels take precedence over HSH predictions.

In our paper, **Raw HSH is used for identification comparisons with other automated methods**, while **all subsequent model-correction methods use the Audit-Fused results** to ensure a consistent identification and correction input.

Results are saved under `03_Poison_Identification/results/CICIDS2018/MITP/rho_1p60/`:

| File | Description |
|---|---|
| `manual_audit_records.csv` | Audited samples and verified labels. |
| `train_hsh_predictions.csv` | Sample-level identification and corrected labels for both variants. |
| `train_hsh_metrics.csv` | Identification precision, recall, and F1 for both variants. |
| `train_corrected_labels_raw_hsh.npy` | Raw HSH-corrected training labels. |
| `train_corrected_labels_audit_fused.npy` | Audit-fused corrected training labels. |
| `train_corrected_labels.npy` | Audit-fused labels (compatibility output). |
| `hsh_results.pt` | Saved HSH results for model correction. |

HSH also identifies and corrects poisoned samples in the validation set, saving the results to `validation_hsh_predictions.csv` and `validation_corrected_labels.npy`.

## 7. One-Shot Kernel Margin Correction

After HSH identification, apply the frozen Layer1 kernel margin correction using HSH-corrected training labels and manually verified clean samples. No victim-model parameters are updated.

```bash
python 04_Correction/frozen_kernel.py \
  --dataset CICIDS2018 \
  --confuse_ratio 1.6 \
  --device cuda:0 \
  --batch-size 128
```

The script loads `03_Poison_Identification/results/CICIDS2018/MITP/rho_1p60/hsh_results.pt`, together with the victim checkpoint and graph datasets referenced in the HSH metadata. The attacked class pair is read from the HSH results.

Outputs are saved under `04_Correction/results/CICIDS2018/MITP/rho_1p60/`:

| Output | File |
|---|---|
| Frozen-kernel correction head | `final_one_shot_correction_head.pt` |
| Victim vs. repaired test metrics | `comparison_with_victim.csv` |
| Fitting parameters and evaluation metrics | `repair_summary.json` |
| Test confusion matrices and classification reports | `full_test_reports/` |
| Validation metrics against observed labels | `validation_observed_labels.json` |
