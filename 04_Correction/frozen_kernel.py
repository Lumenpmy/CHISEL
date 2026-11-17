#!/usr/bin/env python3
# Frozen GraphSAGE Layer1 kernel margin repair, extracted from the original MITP pipeline.
# Frozen Layer1 kernel algorithm preserved; integration targets the current CHISEL layout.
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.utils import to_dense_adj
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
for module_dir in (ROOT / '02_poisoning', ROOT / '03_Poison_Identification'):
    if module_dir.is_dir() and str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))

POOL_MODE = 'legacy'
label_a = None
label_b = None
label_names = None
BEST_MODEL_PATH = None

class GraphDataset(Dataset):
    def __init__(self, data, slices):
        self.data = data
        self.slices = slices
        self.num_graphs = len(slices['y']) - 1

    def __len__(self):
        return self.num_graphs

    def __getitem__(self, idx):
        start_x, end_x = self.slices['x'][idx].item(), self.slices['x'][idx + 1].item()
        start_edge, end_edge = self.slices['edge_index'][idx].item(), self.slices['edge_index'][idx + 1].item()

        node_features = self.data.x[start_x:end_x]
        edge_index = self.data.edge_index[:, start_edge:end_edge]
        adj_matrix = to_dense_adj(edge_index, max_num_nodes=len(node_features)).squeeze(0)
        label = self.data.y[idx]


        return {
            "node_features": node_features,
            "adj_matrix": adj_matrix,
            "label": label,
            "label_gt": self.data.label_gt[idx] if hasattr(self.data, 'label_gt') else label,
            "is_confused": getattr(self.data, 'is_confused', torch.tensor(0))[idx] if hasattr(self.data,
                                                                                              'is_confused') else 0,
            "is_fixed": getattr(self.data, 'is_fixed', torch.tensor(0))[idx] if hasattr(self.data, 'is_fixed') else 0,
            "idx": idx
        }


def collate_fn1(batch):
    node_features_list = [data["node_features"] for data in batch]
    adj_matrices_list = [data["adj_matrix"] for data in batch]
    labels = torch.tensor([data["label"] for data in batch], dtype=torch.long)
    labels_gt = torch.tensor([data["label_gt"] for data in batch], dtype=torch.long)
    is_confused = torch.tensor([data["is_confused"] for data in batch], dtype=torch.long)
    is_fixed = torch.tensor([data["is_fixed"] for data in batch], dtype=torch.long)

    max_nodes = max(nf.shape[0] for nf in node_features_list)
    node_padded = torch.zeros(len(node_features_list), max_nodes, node_features_list[0].shape[-1])
    adj_padded = torch.zeros(len(adj_matrices_list), max_nodes, max_nodes)

    for i, (node_features, adj_matrix) in enumerate(zip(node_features_list, adj_matrices_list)):
        num_nodes = node_features.shape[0]
        node_padded[i, :num_nodes, :] = node_features
        adj_padded[i, :num_nodes, :num_nodes] = adj_matrix

    # ← 加上 idx
    indices = [item["idx"] for item in batch]

    return {
        "node_features": node_padded,
        "adj_matrices": adj_padded,
        "labels": labels,
        "labels_gt": labels_gt,
        "is_confused": is_confused,
        "is_fixed": is_fixed,
        "idx": torch.tensor(indices, dtype=torch.long),   # ← 新增
        "real_node_counts": torch.tensor([nf.shape[0] for nf in node_features_list], dtype=torch.long),
    }


def graph_pool_nodes(node_features, real_node_counts=None, mode=None):
    """Shared graph pooling for HSH and kernel; model forward itself is unchanged.
    legacy: preserve original HSH max+mean across padded length.
    masked: max+mean only over real nodes, independent of padded batch length.
    """
    if mode is None:
        mode = POOL_MODE
    if node_features.ndim != 3:
        raise ValueError(f'Expected [batch,nodes,features], got {tuple(node_features.shape)}')
    if mode == 'legacy':
        return torch.cat([node_features.max(dim=1).values, node_features.mean(dim=1)], dim=1)
    if mode != 'masked':
        raise ValueError(f'Unknown graph pooling mode: {mode}')
    if real_node_counts is None:
        raise RuntimeError('Masked pooling requires real_node_counts from collate_fn1')
    counts = torch.as_tensor(real_node_counts, device=node_features.device, dtype=torch.long).view(-1)
    b, n, _ = node_features.shape
    if counts.numel() != b or bool((counts < 1).any()) or bool((counts > n).any()):
        raise ValueError(f'Invalid real node counts: {counts.tolist()} for shape {tuple(node_features.shape)}')
    mask = torch.arange(n, device=node_features.device)[None, :] < counts[:, None]
    pooled_max = node_features.masked_fill(~mask[..., None], float('-inf')).amax(dim=1)
    pooled_mean = torch.where(mask[..., None], node_features, torch.zeros_like(node_features)).sum(dim=1) / counts[:, None]
    return torch.cat([pooled_max, pooled_mean], dim=1)


def flat(a,dtype=None):
    if isinstance(a,torch.Tensor):a=a.detach().cpu().numpy()
    x=np.asarray(a).reshape(-1)
    return x.astype(dtype,copy=False) if dtype is not None else x


class Layer1Features:
    def __init__(self,model):
        self.value=None
        self.handle=model.graph_net.layer1.register_forward_hook(self._hook)
    def _hook(self,_module,_inp,out):
        if isinstance(out,(tuple,list)):out=out[0]
        if out.ndim!=3:raise RuntimeError(f'Expected node-layer tensor [B,N,D]; got {tuple(out.shape)}')
        # Same graph-wise pooled Layer1 representation as the existing HSH extractor.
        self.value=out
    def close(self):self.handle.remove()


def infer(model,dataset,device,batch_size,collate):
    # Exactly the same graph-pooling policy as HSH; model logits are never altered here.
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=False,drop_last=False,num_workers=0,collate_fn=collate)
    hook=Layer1Features(model);allfeat=[];alllog=[];allidx=[]
    total_padding=0;allcounts=[]
    model.eval()
    try:
        with torch.inference_mode():
            for b in loader:
                logit=model(b['node_features'].to(device),b['adj_matrices'].to(device))
                feat=hook.value.detach().float()
                counts=b['real_node_counts']
                pooled=graph_pool_nodes(feat,counts)
                allfeat.append(pooled.cpu().numpy())
                alllog.append(logit.detach().float().cpu().numpy())
                allidx.append(flat(b['idx'],np.int64))
                total_padding+=int(feat.shape[0]*feat.shape[1]-counts.sum().item())
                allcounts.extend(counts.tolist())
    finally:hook.close()
    feat=np.concatenate(allfeat).astype('float64');log=np.concatenate(alllog).astype('float64')
    ids=np.concatenate(allidx)
    if not np.array_equal(ids,np.arange(len(dataset))):raise RuntimeError('Unstable dataset indices')
    print(f'[Pooling] mode={POOL_MODE} | graphs={len(allcounts)} | real_node_count_range='
          f'{min(allcounts)}..{max(allcounts)} | padded_slots_in_batches={total_padding}')
    return feat,log


def feature_scaler(features,mask):
    # No ground-truth labels; scaling uses observed attacked-pair membership only.
    f=np.asarray(features[mask],np.float64)
    avg=f.mean(0);std=f.std(0);std=np.maximum(std,1e-4)
    return avg,std


def transform(features,avg,std):
    f=np.clip((np.asarray(features,dtype=np.float64)-avg)/std,-8,8)
    f=f/(np.linalg.norm(f,axis=1,keepdims=True)+1e-12)
    return f


def sqdist(A,B):
    d=np.maximum(0,(A*A).sum(1)[:,None]+(B*B).sum(1)[None,:]-2*A@B.T)
    return d


def auto_sigma(X):
    if len(X)<2:return 1.
    rng=np.random.default_rng(1993)
    ids=np.sort(rng.choice(len(X),size=min(len(X),400),replace=False))
    dist=sqdist(X[ids],X[ids]);tri=dist[np.triu_indices(len(ids),1)]
    tri=tri[tri>1e-12]
    return float(max(np.sqrt(np.median(tri)) if len(tri) else 1,1e-3))


def rbf(X,Y,sigma):return np.exp(-sqdist(X,Y)/(2*sigma*sigma))


def pick_balanced_source(hsh,labels_noisy,corrected,corr,emb,ha,hb,cap,seed):
    """Construct unique trusted sources. Verified-clean audit ALWAYS overrides HSH corrections.
    HSH can occasionally mark even verified clean anchors as correction candidates;
    removing overlap only within the same class is insufficient, since a conflicting
    correction places that anchor in the *opposite* target class.
    No ground-truth labels are read by this function.
    """
    n=len(labels_noisy);rng=np.random.default_rng(seed)
    verified=hsh['train_nearest_info']['selected_indices_per_class']
    verified_by_class={}
    for cl in (ha,hb):
        v=verified.get(cl,verified.get(str(cl),[]))
        v=np.unique(flat(v,np.int64))
        if len(v) and (v.min()<0 or v.max()>=n or np.any(labels_noisy[v]!=cl)):
            raise ValueError(f'Invalid verified clean anchor IDs for {cl}')
        verified_by_class[cl]=v
    all_verified=np.concatenate([verified_by_class[ha],verified_by_class[hb]])
    if len(np.unique(all_verified))!=len(all_verified):
        raise RuntimeError('One verified-clean anchor assigned to more than one verified class')
    selected=[];target=[];kind=[];stat={}
    overlap_total=0;conflict_total=0
    for cl in (ha,hb):
        v=verified_by_class[cl]
        c_all=np.flatnonzero(corr&(corrected==cl))
        # Exclude EVERY verified source, including verified samples from the opposite class.
        # Priority: manually verified clean > inferred HSH correction.
        overlap_mask=np.isin(c_all,all_verified)
        c=np.asarray(c_all[~overlap_mask],dtype=np.int64)
        overlap_ids=c_all[overlap_mask]
        conflict_ids=overlap_ids[labels_noisy[overlap_ids]!=cl]
        overlap_total+=len(overlap_ids);conflict_total+=len(conflict_ids)
        if len(c)>cap:
            # Seeded farthest-first on unique graph indices. Identical embeddings
            # can make every remaining distance zero; previously argmax() could
            # pick a graph already present in keep, duplicating source indices.
            subset=np.sort(rng.choice(len(c),size=min(len(c),4000),replace=False))
            cand=c[subset]
            n_keep=min(int(cap),len(cand))
            keep=np.empty(n_keep,dtype=np.int64)
            available=np.ones(len(cand),dtype=bool)
            first=int(rng.integers(0,len(cand)))
            keep[0]=first
            available[first]=False
            best=sqdist(emb[cand],emb[cand[[first]]])[:,0]
            best[~available]=-np.inf
            for step in range(1,n_keep):
                j=int(np.argmax(best))
                if not available[j]:
                    raise RuntimeError('Farthest-first exhausted unused candidate indices')
                keep[step]=j
                available[j]=False
                if step+1<n_keep:
                    best=np.minimum(best,sqdist(emb[cand],emb[cand[[j]]])[:,0])
                    best[~available]=-np.inf
            c=cand[keep]
        ids=np.concatenate((v,c));selected.extend(ids.tolist());target.extend([cl]*len(ids));kind.extend(['verified']*len(v)+['corr']*len(c))
        stat[str(cl)]={'verified':int(len(v)),'corr_used':int(len(c)),'corr_available':int(len(c_all)),
                       'corr_excluded_verified_overlap':int(len(overlap_ids)),
                       'corr_excluded_conflict_with_verified':int(len(conflict_ids))}
    idx=np.asarray(selected,dtype=np.int64);y=np.asarray(target,dtype=np.int64)
    if len(np.unique(idx))!=len(idx):
        unique_ids,frequency=np.unique(idx,return_counts=True)
        repeated=unique_ids[frequency>1]
        raise RuntimeError(f'Duplicate source index after unique farthest-first: {repeated[:20].tolist()}')
    if not (np.any(y==ha) and np.any(y==hb)):raise RuntimeError('Need trustworthy supervision for BOTH pair classes')
    audit={'verified_corr_overlap_removed':int(overlap_total),
           'verified_vs_hsh_label_conflicts':int(conflict_total),
           'policy':'verified_clean_overrides_HSH_Corr_across_both_classes',
           'upstream_hsh_cache_unchanged':True}
    if overlap_total:
        print(f'[One-shot][SOURCE-OVERLAP] Removed {overlap_total} Corr entries already present as verified anchors; '
              f'{conflict_total} disagree with their verified labels. Verified labels take priority.')
    print('[One-shot] Source counts',stat)
    return idx,y,stat,audit


def select_lambda(K,d,margin0,y,ha,hb):
    # Training-only closed-form leave-one-out of corrected/verified TRAIN labels; no test/validation.
    from scipy.linalg import cho_factor,cho_solve
    n=len(d);n0=int(np.sum(y==ha));n1=n-n0
    balancing=np.where(y==ha,n/(2*n0),n/(2*n1))
    sign=np.where(y==ha,1,-1)
    grid=[0.03,0.1,0.3,1.0,3.0]
    results=[];I=np.eye(n)
    for lam in grid:
        A=K+np.diag(lam/np.maximum(balancing,1e-9)+1e-7)
        cf=cho_factor(A,lower=True,check_finite=False)
        alpha=cho_solve(cf,d,check_finite=False)
        diagonal=np.diag(cho_solve(cf,I,check_finite=False))
        loo_m=margin0+d-alpha/np.maximum(diagonal,1e-12)
        signed=sign*loo_m
        loss=np.logaddexp(0,-np.clip(signed,-100,100))
        balanced=float((np.mean(loss[y==ha])+np.mean(loss[y==hb]))/2)
        classacc=float((np.mean(signed[y==ha]>0)+np.mean(signed[y==hb]>0))/2)
        results.append(dict(lam=lam,balanced_loo_logloss=balanced,balanced_loo_accuracy=classacc))
    # Prefer larger regularization for ties.
    selected=min(results,key=lambda r:(round(r['balanced_loo_logloss'],8),-r['lam']))
    lam=selected['lam'];A=K+np.diag(lam/np.maximum(balancing,1e-9)+1e-7)
    cf=cho_factor(A,lower=True,check_finite=False)
    return float(lam),cho_solve(cf,d,check_finite=False),results


def edit_logits(logits,feature,Xcent,alpha,sigma,ha0,hb0,chunk=2048):
    out=np.array(logits,copy=True);base=np.argmax(logits,axis=1)
    for i in range(0,len(out),chunk):
        j=min(len(out),i+chunk)
        l=out[i:j];mask=np.isin(base[i:j],[ha0,hb0])
        if not np.any(mask):continue
        loc=np.flatnonzero(mask)
        residual=rbf(feature[i:j][loc],Xcent,sigma)@alpha
        zH=l[loc,ha0];zB=l[loc,hb0]
        old_m=zH-zB;new_m=old_m+residual
        pair_logsum=np.logaddexp(zH,zB)
        l[loc,ha0]=pair_logsum-np.logaddexp(0,-new_m)
        l[loc,hb0]=pair_logsum-np.logaddexp(0,new_m)
        out[i:j]=l
    # All non-attacked-class logits remain byte-for-byte unchanged.
    six=[c for c in range(out.shape[1]) if c not in (ha0,hb0)]
    assert np.array_equal(out[:,six],logits[:,six])
    return out


def eval_model(logits,y,ha,hb):
    # Validation report only: support both CICIDS2017 (8) and CICIDS2018 (9).
    prediction=np.argmax(logits,axis=1)+1
    n_classes=int(np.asarray(logits).shape[1])
    accs={int(c):float(np.mean(prediction[y==c]==c)) if np.any(y==c) else None
          for c in range(1,n_classes+1)}
    pair=(accs[ha]+accs[hb])/2 if accs[ha] is not None and accs[hb] is not None else None
    others=[v for c,v in accs.items() if c not in (ha,hb) and v is not None]
    other=float(np.mean(others)) if others else None
    result={'pair_macro_accuracy':pair,'other_class_macro_accuracy':other,
            'overall_accuracy':float(np.mean(prediction==y)),
            'per_class_accuracy':accs,'predictions':prediction}
    if n_classes == 8:
        result['other_six_macro_accuracy']=other  # Legacy report compatibility.
    return result


def directional_asr_from_confusion(conf, label_a_id=None, label_b_id=None):
    """Directional misclassification on clean GT: true A -> predicted B and true B -> predicted A.
    Labels in conf are zero-based. Return 0..1 rates, counts, and supports; missing support -> None.
    """
    a = int(label_a if label_a_id is None else label_a_id) - 1
    b = int(label_b if label_b_id is None else label_b_id) - 1
    conf = np.asarray(conf)
    count_ab, count_ba = int(conf[a, b]), int(conf[b, a])
    support_a, support_b = int(conf[a].sum()), int(conf[b].sum())
    rate_ab = count_ab / support_a if support_a else None
    rate_ba = count_ba / support_b if support_b else None
    macro = (rate_ab + rate_ba) / 2 if rate_ab is not None and rate_ba is not None else None
    return {'asr_a_to_b': rate_ab, 'asr_b_to_a': rate_ba, 'asr_macro': macro,
            'asr_support_a': support_a, 'asr_support_b': support_b,
            'asr_count_a_to_b': count_ab, 'asr_count_b_to_a': count_ba}


def infer_repaired_from_head(model, dataset, device, batch_size, head_path):
    """Independent reload-based inference for the deployable model (frozen GraphSAGE + saved head)."""
    payload=torch.load(head_path,map_location='cpu',weights_only=False)
    if not isinstance(payload,dict) or payload.get('method')!='frozen_layer1_kernel_margin_repair':
        raise RuntimeError('Invalid one-shot head file')
    if payload.get('pool_mode') != POOL_MODE:
        raise RuntimeError(f'Head pooling mode {payload.get("pool_mode")} differs from active {POOL_MODE}')
    f,z=infer(model,dataset,device,batch_size,collate_fn1)
    mu=flat(payload['feature_mean'],np.float64)
    std=flat(payload['feature_std'],np.float64)
    X=transform(f,mu,std)
    src=np.asarray(payload['source_layer1'],dtype=np.float64)
    alpha=flat(payload['alpha'],np.float64)
    ha,hb=[int(v) for v in payload['pair']]
    corrected=edit_logits(z,X,src,alpha,float(payload['sigma']),ha-1,hb-1)
    return z,corrected


def evaluate_oneshot_inference(y_true,old_logits,new_logits,save_dir):
    """Exactly the same test metric definitions as the original GPU CFK evaluator."""
    labels_range=list(range(len(label_names)))
    classes_corr=sorted([label_a-1,label_b-1])
    classes_other=[c for c in labels_range if c not in classes_corr]
    y_true=np.asarray(y_true,dtype=np.int64).reshape(-1)-1
    os.makedirs(save_dir,exist_ok=True)
    results={}
    names={i-1:name for i,name in label_names.items()}
    for tag,logits in [('original',old_logits),('repaired',new_logits)]:
        y_pred=np.asarray(logits).argmax(axis=1)
        conf=confusion_matrix(y_true,y_pred,labels=labels_range)
        support=conf.sum(axis=1)
        accs=np.diag(conf)/(support+1e-6)
        test_corr_acc=float(accs[classes_corr].mean())
        test_retain_acc=float(accs[classes_other].mean())
        test_acc=float(accuracy_score(y_true,y_pred))
        test_f1_micro=float(f1_score(y_true,y_pred,average='micro',zero_division=0))
        TP=np.diag(conf);FP=conf.sum(axis=0)-TP;FN=conf.sum(axis=1)-TP
        TN=conf.sum()-(TP+FP+FN)
        test_fpr=float(np.mean(FP/(FP+TN+1e-6)))
        res=dict(test_acc=test_acc,test_f1_micro=test_f1_micro,test_fpr=test_fpr,
                 test_corr_acc=test_corr_acc,test_retain_acc=test_retain_acc,
                 per_class_accuracy={str(c+1):float(accs[c]) for c in labels_range},
                 **directional_asr_from_confusion(conf))
        results[tag]=res
        pd.DataFrame(conf,index=[f'true_{names[i]}' for i in labels_range],
                     columns=[f'pred_{names[i]}' for i in labels_range]).to_csv(
                     os.path.join(save_dir,f'{tag}_confusion_matrix.csv'))
        report=classification_report(y_true,y_pred,labels=labels_range,output_dict=True,digits=5,zero_division=0)
        pd.DataFrame(report).transpose().to_csv(os.path.join(save_dir,f'{tag}_classification_report.csv'))
    pd.DataFrame([{'model': tag, 'label_a': int(label_a), 'label_b': int(label_b),
                   **{k: v for k, v in result.items() if k.startswith('asr_')}}
                  for tag, result in results.items()]).to_csv(
                  os.path.join(save_dir, 'directional_asr.csv'), index=False)
    with open(os.path.join(save_dir, 'directional_asr.json'), 'w', encoding='utf-8') as file:
        json.dump({'pair': [int(label_a), int(label_b)],
                   'original': {k: v for k, v in results['original'].items() if k.startswith('asr_')},
                   'repaired': {k: v for k, v in results['repaired'].items() if k.startswith('asr_')}},
                  file, indent=2, ensure_ascii=False)
    return results


def fit_one_shot_gpu_pipeline(device,model,train_dataset,hsh,batch_size=128,
                              max_corr_per_class=256,margin_target=3.0,
                              source_seed=42,head_path=None):
    """Uses only original victim, verified TRAIN anchors and HSH corrected TRAIN labels."""
    noisy=flat(hsh['labels_noisy'],np.int64)
    corrected=flat(hsh['corrected_labels'],np.int64)
    if len(noisy)!=len(train_dataset) or len(corrected)!=len(noisy):
        raise RuntimeError('HSH labels and reconstructed train graph have different sizes')
    if not np.array_equal(flat(hsh['indices'],np.int64),np.arange(len(train_dataset))):
        raise RuntimeError('HSH index order does not match reconstructed train dataset')
    y_graph=flat(train_dataset.data.y,np.int64)
    if not np.array_equal(y_graph,noisy):
        raise RuntimeError('HSH observed labels differ from the current poisoning run')
    corr=(corrected!=noisy)
    print(f'[One-shot GPU] Frozen Layer1 embeddings: {len(train_dataset)} graphs on {device}')
    features,original_logits=infer(model,train_dataset,device,batch_size,collate_fn1)
    pair=np.isin(noisy,[label_a,label_b])
    if not np.any(pair):raise RuntimeError('No attacked-pair graph found')
    avg,std=feature_scaler(features,pair)
    X=transform(features,avg,std)
    # The existing CFK HSH cache calls this field nearest_info; standalone CPU one-shot used train_nearest_info.
    info=hsh.get('nearest_info',hsh.get('train_nearest_info'))
    if info is None:raise KeyError('HSH cache lacks nearest_info')
    adapted={'train_nearest_info':info}
    sources,y,counts,overlap_audit=pick_balanced_source(
        adapted,noisy,corrected,corr,X,label_a,label_b,max_corr_per_class,source_seed)
    old_margin=original_logits[sources,label_a-1]-original_logits[sources,label_b-1]
    signs=np.where(y==label_a,1.,-1.)
    targets=np.where(signs*old_margin>=margin_target,0.,signs*margin_target-old_margin)
    targets=np.clip(targets,-50,50)
    sigma=auto_sigma(X[sources]);K=rbf(X[sources],X[sources],sigma)
    chosen_lam,alpha,cv=select_lambda(K,targets,old_margin,y,label_a,label_b)
    before=np.argmax(original_logits,axis=1)
    after=np.argmax(edit_logits(original_logits,X,X[sources],alpha,sigma,label_a-1,label_b-1),axis=1)
    print(f'[One-shot GPU] verified+Corr sources={len(sources)} | lambda={chosen_lam} | sigma={sigma:.6f}')
    print(f'[One-shot GPU] changed TRAIN predictions: {int((before!=after).sum())}')
    payload={
        'method':'frozen_layer1_kernel_margin_repair','format_version':1,
        'source_layer1':torch.from_numpy(X[sources].copy()),'alpha':torch.from_numpy(alpha.copy()),
        'feature_mean':torch.from_numpy(avg.copy()),'feature_std':torch.from_numpy(std.copy()),
        'sigma':float(sigma),'lambda':float(chosen_lam),'pair':[int(label_a),int(label_b)],
        'margin_target':float(margin_target),'pool_mode':POOL_MODE,
        'source_ids':torch.from_numpy(sources.copy()),
        'source_target_labels':torch.from_numpy(y.copy()),
        'source_overlap_audit':overlap_audit,'train_label_source':'verified_clean_or_hsh_corrected',
        'frozen_model_path':BEST_MODEL_PATH,'source_counts':counts,
        'algorithm':'same source selection, normalization, RBF and LOO grid as CFK_OneShot_Frozen_Kernel_Repair.py'
    }
    if head_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(head_path)),exist_ok=True)
        torch.save(payload,head_path)
        print(f'[One-shot GPU] Saved deployable correction head: {head_path}')
    summary={
        'method':'one_shot_frozen_graphsage_layer1_kernel_margin_repair',
        'source_counts':counts,'source_overlap_audit':overlap_audit,
        'pool_mode':POOL_MODE,
        'n_train':int(len(train_dataset)),'n_sources':int(len(sources)),
        'n_corr':int(corr.sum()),'n_retain':int((~corr).sum()),
        'selected_lambda':float(chosen_lam),'lambda_loo_candidates':cv,
        'kernel_sigma':float(sigma),'train_predictions_changed':int((before!=after).sum()),
        'train_predictions_changed_among_pair_retain':int(np.sum((before!=after)&(~corr)&pair)),
        'uses_observed_pair_retain_ce':False,'uses_poisoned_validation_for_selection':False,
        'uses_clean_test_for_fit_or_selection':False,
        'kernel_fit_uses_train_ground_truth_directly':False,
        'upstream_hsh_verified_clean_anchors_simulate_manual_audit_using_train_ground_truth':True,
        'fit_device':'CPU float64/scipy.linalg (matches prior tested one-shot implementation)',
        'feature_extraction_device':str(device),
    }
    return summary


# -----------------------------------------------------------------------------
# Standalone HSH -> frozen kernel integration. No HSH/poisoning is rerun here.
# -----------------------------------------------------------------------------
def _as_path(path, *, hsh_dir=None):
    """Resolve a path saved in HSH metadata, including project relocations.

    Never silently select a file from a different experiment: ambiguous rebasing
    produces an error; callers may supply --model-path/--train-graphs/--eval-graphs.
    """
    value=Path(path).expanduser()
    candidates=[value]
    if not value.is_absolute():
        candidates.extend([ROOT/value, Path.cwd()/value])
        if hsh_dir is not None:
            candidates.append(Path(hsh_dir)/value)
    # Metadata can contain absolute paths created on another machine. Rebase
    # only at a named project artifact directory, preserving the full suffix.
    parts=value.parts
    anchors={'optuna_results','graph','02_poisoning'}
    for j,part in enumerate(parts):
        if part in anchors or part.startswith('cached_graph_datasets_'):
            candidates.append(ROOT.joinpath(*parts[j:]))
    found=[]
    for c in candidates:
        if c.is_file():
            p=c.resolve()
            if p not in found:found.append(p)
    if len(found)>1:
        raise RuntimeError(f'Ambiguous artifact path {path}: {[str(p) for p in found]}')
    return found[0] if found else (value if value.is_absolute() else ROOT/value)


def _discover_hsh_results(ratio, dataset=None, explicit_path=None):
    """Find the HSH output inside 03_Poison_Identification/results.

    Prefer the original per-dataset/MITP/rho directory. For custom --output-dir
    from the HSH run, inspect only tiny run_manifest.json files (never read all
    large HSH tensors just to locate a candidate).
    """
    if explicit_path is not None:
        path=_as_path(explicit_path)
        if path.is_dir():path=path/'hsh_results.pt'
        if not path.is_file():
            raise FileNotFoundError(f'Cannot find HSH result at {path}')
        return path
    base=ROOT/'03_Poison_Identification'/'results'
    tag=f'{float(ratio):.2f}'.replace('.','p')
    if dataset is not None:
        direct=base/dataset/'MITP'/f'rho_{tag}'/'hsh_results.pt'
        if direct.is_file():return direct.resolve()
    matches=[]
    for path in sorted(base.rglob('hsh_results.pt')) if base.is_dir() else []:
        manifest=path.parent/'run_manifest.json'
        if manifest.is_file():
            try:
                meta=json.loads(manifest.read_text(encoding='utf-8'))
            except (OSError,ValueError):
                continue
            if meta.get('attack_name')!='MITP':continue
            if dataset is not None and meta.get('dataset_name')!=dataset:continue
            try:
                if not np.isclose(float(meta['confuse_ratio']), float(ratio)):
                    continue
            except (KeyError,ValueError,TypeError):
                continue
        else:
            if path.parent.name not in (f'rho_{tag}',f"rho_{str(float(ratio)).replace('.','p')}"):
                continue
            if dataset is not None and dataset not in path.parts:
                continue
        matches.append(path.resolve())
    if len(matches)==1:return matches[0]
    if not matches:
        raise FileNotFoundError(
            f'Cannot find HSH output for dataset={dataset or "any"}, ratio={ratio} under {base}. '
            f'Run 03_Poison_Identification/HSH.py with --output-dir pointing there, '
            f'or pass --hsh-results /path/to/hsh_results.pt explicitly.')
    raise RuntimeError('Multiple HSH results match this ratio; pass --hsh-results explicitly: '
                       + ', '.join(map(str,matches)))


def _require_source_files(hsh_path, overrides):
    hsh_path=_as_path(hsh_path)
    if not hsh_path.is_file():
        raise FileNotFoundError(f'HSH result not found: {hsh_path}. Run 03_Poison_Identification/HSH.py first.')
    hsh=torch.load(hsh_path,map_location='cpu',weights_only=False)
    if not isinstance(hsh,dict):
        raise TypeError(f'Invalid HSH results format: {hsh_path}')
    meta=hsh.get('metadata',{})
    for field in ('victim_model_path','train_graphs','eval_graphs'):
        if field not in meta and overrides.get(field) is None:
            raise KeyError(f'HSH cache missing {field}; provide its CLI override')
    paths={key:_as_path(overrides[key] if overrides.get(key) is not None else meta[key],
                        hsh_dir=hsh_path.parent)
           for key in ('victim_model_path','train_graphs','eval_graphs')}
    for key,path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'{key} not found: {path}. '
                                    f'If the project was moved, use the matching CLI path override.')
    return hsh_path,hsh,meta,paths

def validate_hsh_inputs(hsh, meta, train_bundle, hsh_path, requested_ratio=None):
    if meta.get('attack_name') != 'MITP':
        raise ValueError(f'Expected MITP HSH result, got {meta.get("attack_name")}')
    if meta.get('pool_mode') != 'legacy':
        raise ValueError('HSH representations must use pool_mode=legacy for this frozen-kernel run')
    if requested_ratio is not None and not np.isclose(float(meta.get('confuse_ratio', -999)), requested_ratio):
        raise ValueError(f'Poisoning-ratio mismatch: HSH={meta.get("confuse_ratio")}, CLI={requested_ratio}')
    pair = [int(c) for c in hsh['attack_pair']]
    if len(pair) != 2 or len(set(pair)) != 2 or min(pair) < 1 or max(pair) > int(meta['num_classes']):
        raise ValueError(f'Invalid HSH-discovered pair: {pair}')
    if pair != [int(v) for v in meta.get('detected_pair', pair)]:
        raise ValueError('HSH pair mismatch with metadata')
    if 'all_confused' not in train_bundle:
        raise KeyError('Poisoned training graph bundle missing all_confused')
    train_data = train_bundle['all_confused']
    if not ('data' in train_data and 'slices' in train_data):
        raise KeyError('Malformed training graph bundle')
    noisy = flat(hsh['labels_noisy'], np.int64)
    corrected = flat(hsh['corrected_labels'], np.int64)
    indices = flat(hsh['indices'], np.int64)
    graph_y = flat(train_data['data'].y, np.int64)
    if not (len(noisy) == len(corrected) == len(indices) == len(graph_y)):
        raise ValueError('HSH arrays and graph bundle sizes disagree')
    if not np.array_equal(indices, np.arange(len(indices))) or not np.array_equal(noisy, graph_y):
        raise ValueError('HSH training graph indices/observed labels are misaligned')
    saved_npy = hsh_path.parent / 'train_corrected_labels.npy'
    if saved_npy.is_file() and not np.array_equal(corrected, np.load(saved_npy)):
        raise ValueError('HSH tensor cache and train_corrected_labels.npy disagree')
    info = hsh['nearest_info']
    anchors = info['selected_indices_per_class']
    for cls in pair:
        ids = flat(anchors.get(cls, anchors.get(str(cls), [])), np.int64)
        if len(ids) == 0:
            raise ValueError(f'No verified-clean anchor for attacked class {cls}')
        if ids.min() < 0 or ids.max() >= len(noisy) or np.any(noisy[ids] != cls):
            raise ValueError(f'Invalid audited training anchors for class {cls}')
    changed = corrected != noisy
    if np.any(~np.isin(noisy[changed], pair)) or np.any(~np.isin(corrected[changed], pair)):
        raise ValueError('HSH corrections modify a class outside the discovered attacked pair')
    if np.any(~np.isin(noisy, np.arange(1, int(meta['num_classes']) + 1))):
        raise ValueError('Invalid observed class IDs in HSH input')
    return pair


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def build_parser():
    p = argparse.ArgumentParser(description='Frozen Layer1 Kernel Repair from standalone HSH output')
    p.add_argument('--hsh-results', type=Path, default=None,
                   help='03_Poison_Identification/results/<dataset>/MITP/rho_<ratio>/hsh_results.pt')
    p.add_argument('--confuse_ratio', type=float, default=1.6)
    p.add_argument('--dataset', default=None, help='Optional, validated against HSH metadata')
    p.add_argument('--device', default='auto')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--max-corr-per-class', type=int, default=256)
    p.add_argument('--margin-target', type=float, default=3.0)
    p.add_argument('--seed', type=int, default=None, help='Default: HSH run seed')
    p.add_argument('--model-path', type=Path, default=None)
    p.add_argument('--train-graphs', type=Path, default=None)
    p.add_argument('--eval-graphs', type=Path, default=None)
    p.add_argument('--output-dir', type=Path, default=None)
    p.add_argument('--skip-validation-report', action='store_true')
    return p


def run(args):
    global label_a, label_b, label_names, BEST_MODEL_PATH
    if args.batch_size <= 0 or args.max_corr_per_class <= 0 or args.margin_target <= 0:
        raise ValueError('batch-size, max-corr-per-class and margin-target must be positive')
    from HSH import load_model, read_graph_bundle, load_label_names
    ratio_tag = f'{float(args.confuse_ratio):.2f}'.replace('.', 'p')
    hsh_path = _discover_hsh_results(args.confuse_ratio, args.dataset, args.hsh_results)
    overrides = {'victim_model_path': args.model_path,
                 'train_graphs': args.train_graphs, 'eval_graphs': args.eval_graphs}
    hsh_path, hsh, meta, input_paths = _require_source_files(hsh_path, overrides)
    dataset = meta['dataset_name']
    if args.dataset is not None and args.dataset != dataset:
        raise ValueError(f'Dataset mismatch: requested {args.dataset}, HSH={dataset}')
    train_bundle = read_graph_bundle(input_paths['train_graphs'])
    eval_bundle = read_graph_bundle(input_paths['eval_graphs'])
    pair = validate_hsh_inputs(hsh, meta, train_bundle, hsh_path, args.confuse_ratio)
    label_a, label_b = pair
    label_names = load_label_names(dataset, int(meta['num_classes']))
    BEST_MODEL_PATH = str(input_paths['victim_model_path'])
    seed = int(meta['seed']) if args.seed is None else int(args.seed)
    seed_everything(seed)
    out = Path(args.output_dir) if args.output_dir else (
        ROOT / '04_Correction' / 'results' / dataset / 'MITP' / f'rho_{ratio_tag}')
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available')
    model = load_model(input_paths['victim_model_path'], int(meta['num_classes']), device)
    if not all(not p.requires_grad for p in model.parameters()):
        raise RuntimeError('Victim must be frozen')
    train = train_bundle['all_confused']
    train_dataset = GraphDataset(train['data'], train['slices'])
    test_dataset = GraphDataset(eval_bundle['test_data'], eval_bundle['test_slices'])
    print(f'[Frozen kernel] {dataset} | MITP | pair {label_a}<->{label_b} | '
          f'ratio {args.confuse_ratio} | train={len(train_dataset)} | test={len(test_dataset)}')
    print(f'[Frozen kernel] Reading verified-clean indices and HSH-corrected labels: {hsh_path}')
    print(f'[Frozen kernel] Frozen victim: {BEST_MODEL_PATH}')
    head_path = out / 'final_one_shot_correction_head.pt'
    summary = fit_one_shot_gpu_pipeline(
        device=device, model=model, train_dataset=train_dataset, hsh=hsh,
        batch_size=args.batch_size, max_corr_per_class=args.max_corr_per_class,
        margin_target=args.margin_target, source_seed=seed, head_path=str(head_path))
    old_test, repaired_test = infer_repaired_from_head(
        model, test_dataset, device, args.batch_size, str(head_path))
    test_y = flat(test_dataset.data.y, np.int64)
    scores = evaluate_oneshot_inference(test_y, old_test, repaired_test,
                                        str(out / 'full_test_reports'))
    # No validation labels influence the fitting or the lambda selection.
    val_scores = None
    if not args.skip_validation_report and 'valid_data' in eval_bundle:
        val_dataset = GraphDataset(eval_bundle['valid_data'], eval_bundle['valid_slices'])
        old_val, repaired_val = infer_repaired_from_head(
            model, val_dataset, device, args.batch_size, str(head_path))
        val_labels = flat(val_dataset.data.y, np.int64)
        val_scores = {'original': eval_model(old_val, val_labels, label_a, label_b),
                      'repaired': eval_model(repaired_val, val_labels, label_a, label_b)}
        # Remove predictions from the JSON report; they are not used for model selection.
        val_scores = {name: {k:v for k,v in vals.items() if k!='predictions'}
                      for name,vals in val_scores.items()}
        with (out / 'validation_observed_labels.json').open('w', encoding='utf-8') as f:
            json.dump(val_scores, f, indent=2, ensure_ascii=False)
    manifest = {'method':'frozen_layer1_kernel_margin_repair',
                'dataset': dataset, 'attack': 'MITP', 'ratio': float(args.confuse_ratio),
                'attack_pair_discovered_by_hsh': pair, 'seed': seed,
                'source_hsh_cache': str(hsh_path), 'victim_model': BEST_MODEL_PATH,
                'train_graphs':str(input_paths['train_graphs']),
                'eval_graphs':str(input_paths['eval_graphs']),
                'pool_mode':POOL_MODE, 'batch_size':args.batch_size,
                'max_corr_per_class':args.max_corr_per_class,
                'margin_target':args.margin_target,
                'lambda_selection':'training_only_class_balanced_loo',
                'verification':'simulated_manual_audit_train_only',
                'uses_validation_labels_for_training_or_selection':False,
                'uses_test_labels_for_training_or_selection':False,
                'source_summary':summary}
    with (out / 'repair_summary.json').open('w', encoding='utf-8') as f:
        json.dump({'run': manifest, 'clean_test': scores, 'validation_observed':val_scores},
                  f, indent=2, ensure_ascii=False)
    pd.DataFrame([{'model': name, 'acc_corr': vals['test_corr_acc'],
                   'acc_retain': vals['test_retain_acc'],
                   'acc_all': vals['test_acc'],
                   'asr_a_to_b': vals['asr_a_to_b'], 'asr_b_to_a': vals['asr_b_to_a']}
                  for name,vals in scores.items()]).to_csv(
                  out / 'comparison_with_victim.csv',index=False)
    print(f'[Frozen kernel] Original test corr={scores["original"]["test_corr_acc"]*100:.2f}%, '
          f'retain={scores["original"]["test_retain_acc"]*100:.2f}%')
    print(f'[Frozen kernel] Repaired test corr={scores["repaired"]["test_corr_acc"]*100:.2f}%, '
          f'retain={scores["repaired"]["test_retain_acc"]*100:.2f}%')
    print(f'[Frozen kernel] Saved: {out}')
    return {'summary':summary,'test_metrics':scores,'output_dir':str(out)}


def main():
    run(build_parser().parse_args())


if __name__ == '__main__':
    main()
