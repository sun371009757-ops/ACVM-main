

import numpy as np
import torchvision
from sklearn.model_selection import KFold
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
from torchvision import transforms
import os
from PIL import Image

# Image statistics
RGB_statistics = {
    'iNaturalist18': {
        'mean': [0.466, 0.471, 0.380],
        'std': [0.195, 0.194, 0.192]
    },
    'default': {
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225]
    }
}


# Data transformation with augmentation
def get_data_transform(split, rgb_mean, rbg_std, key='default'):
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(rgb_mean, rbg_std)
        ]) if key == 'iNaturalist18' else transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0),
            transforms.ToTensor(),
            transforms.Normalize(rgb_mean, rbg_std)
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(rgb_mean, rbg_std)
        ]),
        'test': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(rgb_mean, rbg_std)
        ])
    }
    return data_transforms[split]


# Dataset
class LT_Dataset(Dataset):

    def __init__(self, root, txt, transform=None):
        self.img_path = []
        self.labels = []
        self.transform = transform
        with open(txt) as f:
            for line in f:
                image_path = line.split()[0].replace('train', 'ILSVRC2012_img_train')
                if 'val' in image_path:
                    image_name = image_path.split('/')[-1]
                    image_path = os.path.join('ILSVRC2012_img_val', image_name)
                self.img_path.append(os.path.join(root, image_path))
                self.labels.append(int(line.split()[1]))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        path = self.img_path[index]
        label = self.labels[index]

        with open(path, 'rb') as f:
            sample = Image.open(f).convert('RGB')

        if self.transform is not None:
            sample = self.transform(sample)

        return sample, label, index


# Load datasets
def load_data(data_root, dataset, phase, batch_size, args, sampler_dic=None, cls_diff=None, num_workers=4,
              test_open=False,
              shuffle=True):
    if phase == 'train_plain':
        txt_split = 'train'
    elif phase == 'train_val':
        txt_split = 'val'
        phase = 'train'
    elif phase == 'sub_data':
        txt_split = 'train'
    else:
        txt_split = phase
    txt = './data/%s/%s_%s.txt' % (dataset, dataset, txt_split)
    # txt = './data/%s/%s_%s.txt'%(dataset, dataset, (phase if phase != 'train_plain' else 'train'))

    print('Loading data from %s' % (txt))

    if dataset == 'iNaturalist18':
        print('===> Loading iNaturalist18 statistics')
        key = 'iNaturalist18'
    else:
        key = 'default'
    rgb_mean, rgb_std = RGB_statistics[key]['mean'], RGB_statistics[key]['std']

    if phase not in ['train', 'val']:
        transform = get_data_transform('test', rgb_mean, rgb_std, key)
    else:
        transform = get_data_transform(phase, rgb_mean, rgb_std, key)

    print('Use data transformation:', transform)

    set_ = LT_Dataset(data_root, txt, transform)
    print(len(set_))

    if phase == 'test' and test_open:
        open_txt = './data/%s/%s_open.txt' % (dataset, dataset)
        print('Testing with opensets from %s' % (open_txt))
        open_set_ = LT_Dataset('./data/%s/%s_open' % (dataset, dataset), open_txt, transform)
        set_ = ConcatDataset([set_, open_set_])

    if sampler_dic and phase == 'train':
        print('Using sampler: ', sampler_dic['sampler'])
        # print('Sample %s samples per-class.' % sampler_dic['num_samples_cls'])
        print('Sampler parameters: ', sampler_dic['params'])

        return DataLoader(dataset=set_, batch_size=batch_size, shuffle=False,
                          sampler=sampler_dic['sampler'](set_, **sampler_dic['params']),
                          num_workers=num_workers)
    else:
        print('No sampler.')
        print('Shuffle is %s.' % (shuffle))
        if phase == 'sub_data':
            # 第一个列表：k个子模型的训练集加载器
            # 第二个列表：k个子模型的验证集加载器
            sub_dataLoader = [[], []]
            k_fold_train_data, k_fold_val_data = create_k_fold_data(set_, args)
            for i in range(args.k_size):  # 遍历 KFold 切分的子集
                print(f"Type of k_fold_train_data[{i}]: {type(k_fold_train_data[i])}")
                sub_dataLoader[0].append(DataLoader(dataset=k_fold_train_data[i], batch_size=batch_size, shuffle=True,
                                                    num_workers=num_workers))
                sub_dataLoader[1].append(DataLoader(dataset=k_fold_val_data[i], batch_size=batch_size, shuffle=True,
                                                    num_workers=num_workers))
            return sub_dataLoader
        return DataLoader(dataset=set_, batch_size=batch_size,
                          shuffle=shuffle, num_workers=num_workers)


def create_k_fold_data(dataset, args):
    train_datasets = []
    val_datasets = []
    kf = KFold(n_splits=args.k_size, shuffle=True)
    for fold, (train_index, val_index) in enumerate(kf.split(dataset)):
        print(f"Fold {fold + 1}")
        train_datasets.append(Subset(dataset, train_index))
        val_datasets.append(Subset(dataset, val_index))
    return train_datasets, val_datasets
