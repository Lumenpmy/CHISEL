import copy
import os
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, InMemoryDataset

class GraphMitDataset(InMemoryDataset):

    def __init__(self, root, label_dict, node_counts, src_data, mode='test', train_stats_path=None, transform=None, pre_transform=None):
        self.node_counts = node_counts
        self.root = root
        for label_name, label_value in label_dict.items():
            setattr(self, label_name, label_value)
        self.labels = list(label_dict.values())
        self.node_counts = node_counts
        self.var_size = 5
        self.mode = mode
        self.train_stats_path = train_stats_path
        if mode in ['valid', 'test']:
            if train_stats_path is None or not os.path.exists(train_stats_path):
                raise FileNotFoundError(f'[{mode}] requires training normalization statistics, missing file: {train_stats_path}')
            self.train_stats = torch.load(train_stats_path, weights_only=False)
        else:
            self.train_stats = None
        self.src_data = src_data
        self.break_num = 100000
        super(GraphMitDataset, self).__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return ['file_1', 'file_2']

    @property
    def processed_file_names(self):
        return ['data.pt']

    def download(self):
        pass

    def node_features(self, floor_num: int, direction: [], pkt_size: [], same_floor_dict: {}):
        pic_features_vec = []
        node_vec = []
        same_floor_num = 0
        last_floor_num = 0
        next_floor_num = 0
        same_floor_size = 0
        last_floor_size = 0
        next_floor_size = 0
        for floor in range(0, floor_num + 1):
            if floor == 0:
                for node_same in same_floor_dict[floor]:
                    same_floor_size += int(pkt_size[node_same])
                if floor_num != 0:
                    for node_next in same_floor_dict[floor + 1]:
                        next_floor_size += int(pkt_size[node_next])
                    next_floor_num = len(same_floor_dict[floor + 1])
                same_floor_num = len(same_floor_dict[floor])
                for node in same_floor_dict[floor]:
                    if direction[node] == '1':
                        node_vec.append(int(pkt_size[node]))
                    elif direction[node] == '0':
                        node_vec.append(0 - int(pkt_size[node]))
                    node_vec.append(same_floor_num)
                    node_vec.append(last_floor_num)
                    node_vec.append(next_floor_num)
                    node_vec.append(last_floor_num / same_floor_num)
                    node_vec.append(next_floor_num / same_floor_num)
                    node_vec.append(same_floor_size)
                    node_vec.append(last_floor_size)
                    node_vec.append(next_floor_size)
                    node_vec.append(int(pkt_size[node]) / same_floor_size if same_floor_size != 0 else 0.0)
                    node_vec.append(same_floor_size / same_floor_num)
                    if last_floor_size == 0:
                        node_vec.append(0)
                    else:
                        node_vec.append(same_floor_size / last_floor_size)
                    if next_floor_size == 0:
                        node_vec.append(0)
                    else:
                        node_vec.append(same_floor_size / next_floor_size)
                    pic_features_vec.append(copy.deepcopy(node_vec))
                    node_vec.clear()
            elif floor == floor_num:
                for node_same in same_floor_dict[floor]:
                    same_floor_size += int(pkt_size[node_same])
                for node_last in same_floor_dict[floor - 1]:
                    last_floor_size += int(pkt_size[node_last])
                same_floor_num = len(same_floor_dict[floor])
                last_floor_num = len(same_floor_dict[floor - 1])
                for node in same_floor_dict[floor]:
                    if direction[node] == '1':
                        node_vec.append(int(pkt_size[node]))
                    elif direction[node] == '0':
                        node_vec.append(0 - int(pkt_size[node]))
                    node_vec.append(same_floor_num)
                    node_vec.append(last_floor_num)
                    node_vec.append(next_floor_num)
                    node_vec.append(last_floor_num / same_floor_num)
                    node_vec.append(next_floor_num / same_floor_num)
                    node_vec.append(same_floor_size)
                    node_vec.append(last_floor_size)
                    node_vec.append(next_floor_size)
                    node_vec.append(int(pkt_size[node]) / same_floor_size if same_floor_size != 0 else 0.0)
                    node_vec.append(same_floor_size / same_floor_num)
                    if last_floor_size == 0:
                        node_vec.append(0)
                    else:
                        node_vec.append(same_floor_size / last_floor_size)
                    if next_floor_size == 0:
                        node_vec.append(0)
                    else:
                        node_vec.append(same_floor_size / next_floor_size)
                    pic_features_vec.append(copy.deepcopy(node_vec))
                    node_vec.clear()
            else:
                for node_same in same_floor_dict[floor]:
                    same_floor_size += int(pkt_size[node_same])
                for node_last in same_floor_dict[floor - 1]:
                    last_floor_size += int(pkt_size[node_last])
                for node_next in same_floor_dict[floor + 1]:
                    next_floor_size += int(pkt_size[node_next])
                same_floor_num = len(same_floor_dict[floor])
                last_floor_num = len(same_floor_dict[floor - 1])
                next_floor_num = len(same_floor_dict[floor + 1])
                for node in same_floor_dict[floor]:
                    if direction[node] == '1':
                        node_vec.append(int(pkt_size[node]))
                    elif direction[node] == '0':
                        node_vec.append(0 - int(pkt_size[node]))
                    node_vec.append(same_floor_num)
                    node_vec.append(last_floor_num)
                    node_vec.append(next_floor_num)
                    node_vec.append(last_floor_num / same_floor_num)
                    node_vec.append(next_floor_num / same_floor_num)
                    node_vec.append(same_floor_size)
                    node_vec.append(last_floor_size)
                    node_vec.append(next_floor_size)
                    node_vec.append(int(pkt_size[node]) / same_floor_size if same_floor_size != 0 else 0.0)
                    node_vec.append(same_floor_size / same_floor_num)
                    if last_floor_size == 0:
                        node_vec.append(0)
                    else:
                        node_vec.append(same_floor_size / last_floor_size)
                    if next_floor_size == 0:
                        node_vec.append(0)
                    else:
                        node_vec.append(same_floor_size / next_floor_size)
                    pic_features_vec.append(copy.deepcopy(node_vec))
                    node_vec.clear()
            same_floor_num = 0
            last_floor_num = 0
            next_floor_num = 0
            same_floor_size = 0
            last_floor_size = 0
            next_floor_size = 0
        return pic_features_vec

    def generate_new_graph(self, direction_list: [], pkt_size_list: [], label):
        dir_length = len(direction_list)
        neighbor_matrix = np.zeros((dir_length, dir_length))
        change_flag = direction_list[0]
        same_floor_dict = {}
        floor_num = 0
        edge_attr_list = []
        for index in range(0, dir_length):
            if index == 0:
                same_floor_dict.update({floor_num: [index]})
                continue
            if direction_list[index] == change_flag:
                same_floor_dict[floor_num].append(index)
            else:
                floor_num += 1
                change_flag = direction_list[index]
                same_floor_dict.update({floor_num: [index]})
        for i in range(0, floor_num + 1):
            for seq_index, seq in enumerate(same_floor_dict[i]):
                if seq_index == 0:
                    continue
                neighbor_matrix[seq][seq - 1] = 1
                neighbor_matrix[seq - 1][seq] = 1
            if i == 0:
                continue
            for last_seq in same_floor_dict[i - 1]:
                for this_seq in same_floor_dict[i]:
                    neighbor_matrix[this_seq][last_seq] = 1
                    neighbor_matrix[last_seq][this_seq] = 1
        edge_index = np.argwhere(neighbor_matrix == 1).tolist()
        Y = [int(label)]
        return (edge_index, Y, self.node_features(floor_num, direction_list, pkt_size_list, same_floor_dict))

    def process(self):
        data_src = self.src_data
        valid_indices = []
        data_list = []
        num_labels = len(self.labels)
        all_features = []
        for i in range(1, num_labels + 1):
            label_data = data_src.loc[data_src['label'] == i]
            label_indices = label_data.index.tolist()
            pkt_direction_list = label_data['udps.bi_flow_pkt_direction'].tolist()
            pkt_size_list = label_data['udps.bi_pkt_size'].tolist()
            payload_hex_list = label_data['udps.bi_payload_hex'].tolist()
            print(f'label{i} length: {len(pkt_direction_list)}')
            index_cnt = 0
            start_len = len(data_list)
            for index in range(len(pkt_direction_list)):
                if pkt_direction_list[index] != pkt_direction_list[index]:
                    continue
                if not isinstance(pkt_direction_list[index], str) or len(pkt_direction_list[index].strip()) <= 1:
                    continue
                temp_list = pkt_direction_list[index].split(' ')
                pkt_size_temp = pkt_size_list[index].split(' ')
                temp_list.pop()
                pkt_size_temp.pop()
                if len(temp_list) < self.var_size or (np.array(temp_list[0:self.node_counts]) == '1').all() or (np.array(temp_list[0:self.node_counts]) == '0').all():
                    continue
                if isinstance(payload_hex_list[index], str) and payload_hex_list[index].strip() == '[]':
                    continue
                temp_list = temp_list[0:self.node_counts]
                pkt_size_temp = pkt_size_temp[0:self.node_counts]
                valid_indices.append(label_indices[index])
                label_attr_name = f'label{i}'
                Y_label = getattr(self, label_attr_name)
                edge_index, Y, x = self.generate_new_graph(temp_list, pkt_size_list=pkt_size_temp, label=Y_label)
                x_tensor = torch.tensor(x, dtype=torch.float)
                all_features.append(x_tensor)
                edge_index = torch.tensor(edge_index, dtype=torch.long)
                Y = torch.tensor(Y, dtype=torch.long)
                x = torch.tensor(x, dtype=torch.float)
                data = Data(x=x, edge_index=edge_index.t().contiguous(), y=Y)
                data_list.append(data)
                index_cnt += 1
                if self.break_num == index_cnt:
                    break
            end_len = len(data_list)
            print(f'label{i} has {end_len - start_len} samples')
        print(f'[Graph dataset] total={len(data_list)}')
        if self.mode == 'train':
            train_features = torch.cat(all_features, dim=0)
            mean = train_features.mean(dim=0, keepdim=True)
            std = train_features.std(dim=0, keepdim=True)
            if self.train_stats_path is not None:
                save_path = self.train_stats_path
            else:
                save_path = os.path.join(self.processed_dir, 'normalization_stats.pt')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({'mean': mean, 'std': std}, save_path)
            print(f'Saved training normalization statistics: {save_path}')
        else:
            if self.train_stats is None:
                raise ValueError(f'{self.mode} requires train_stats_path!')
            mean = self.train_stats['mean']
            std = self.train_stats['std']
            print(f'Loading training normalization statistics (mode={self.mode})')
        for data in data_list:
            data.x = (data.x - mean) / (std + 1e-08)
        valid_indices_df = pd.DataFrame(valid_indices, columns=['valid_indices'])
        valid_indices_save_path = os.path.join(self.processed_dir, f'valid_indices_{self.mode}.csv')
        os.makedirs(os.path.dirname(valid_indices_save_path), exist_ok=True)
        valid_indices_df.to_csv(valid_indices_save_path, index=False)
        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
