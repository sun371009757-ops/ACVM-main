

import numpy as np
import torch


class AverageMeter(object):

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def sigmoid(x):
    return (1 / (1 + np.exp(-x)))


def compute_weights(class_wise_accuracy, tau='dynamic', normalize=True, epsilon=0.01):
    if tau == 'dynamic':
        bias = np.max(class_wise_accuracy) / (np.min(class_wise_accuracy) + epsilon)
        tau = 2 * sigmoid(bias - 1)
    else:
        tau = float(tau)
    cdb_weights = (1 - class_wise_accuracy) ** tau
    assert (cdb_weights < 0).sum() == 0
    if normalize:
        cdb_weights = cdb_weights / cdb_weights.sum() * len(
            cdb_weights)  # normalizing weights to make sum of weights = number of classes

    return torch.FloatTensor(cdb_weights).cuda()


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].contiguous().view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res
