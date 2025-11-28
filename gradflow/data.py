import numpy as np
from .tensor import Tensor

class Dataset:
    def __init__(self):
        pass
    def __len__(self):
        raise NotImplementedError
    def __getitem__(self, idx):
        raise NotImplementedError

class TensorDataset(Dataset):
    def __init__(self, *tensors):
        self.tensors = tensors
        assert all(t.shape[0] == tensors[0].shape[0] for t in tensors)

    def __len__(self):
        return self.tensors[0].shape[0]

    def __getitem__(self, idx):
        # Indexing support from Phase 1 tensor
        return tuple(t[idx] for t in self.tensors)

class DataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False, drop_last=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self):
        n = len(self.dataset)
        indices = np.arange(n)
        if self.shuffle:
            np.random.shuffle(indices)
            
        for i in range(0, n, self.batch_size):
            if self.drop_last and i + self.batch_size > n:
                break
                
            batch_indices = indices[i : i + self.batch_size]
            if len(batch_indices) < self.batch_size and self.drop_last:
                continue
                
            # Fetch batch
            batch = []
            # We can use dataset[batch_indices] if supported, but generic Dataset is element-wise.
            # Optimized: If TensorDataset, use slice/indexing directly on tensors?
            # But generic loop:
            
            samples = [self.dataset[idx] for idx in batch_indices]
            
            # Collate
            # Assume samples are tuples of tensors or numpy arrays
            # Transpose list of tuples -> tuple of lists
            transposed = zip(*samples)
            
            # Stack
            batch_tensors = []
            for item_list in transposed:
                # item_list is list of Tensors or arrays
                # Stack into new Tensor
                # 1. Convert to numpy list
                np_list = [x.numpy() if isinstance(x, Tensor) else x for x in item_list]
                stacked = np.stack(np_list, axis=0)
                # 2. Create Tensor
                # Device? Default CPU for loader. User moves to GPU.
                batch_tensors.append(Tensor(stacked))
                
            yield tuple(batch_tensors)

    def __len__(self):
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size
