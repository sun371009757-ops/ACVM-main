

import os
import copy
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
from utils import *
from logger import Logger
import time
import numpy as np
import warnings
import pdb
from data import dataloader

data_root = {'ImageNet': './data/ImageNet2012',
             'Places': '/datasets01_101/Places365/041019',
             'iNaturalist18': '/checkpoint/bykang/iNaturalist18'}

val_as_train = False


def split2phase(split):
    if split == 'train' and val_as_train:
        return 'train_val'
    else:
        return split


class model():

    def __init__(self, config, data, args, test=False):

        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.config = config
        self.training_opt = self.config['training_opt']
        self.memory = self.config['memory']
        self.data = data
        self.test_mode = test
        self.num_gpus = torch.cuda.device_count()
        self.do_shuffle = config['shuffle'] if 'shuffle' in config else False
        self.class_difficulty = np.ones(self.training_opt['num_classes'])
        self.is_cdb = False
        # Setup logger
        self.logger = Logger(self.training_opt['log_dir'])
        self.args = args

        # Initialize model
        self.init_models()

        # Load pre-trained model parameters
        if 'model_dir' in self.config and self.config['model_dir'] is not None:
            self.load_model(self.config['model_dir'])

        # Under training mode, initialize training steps, optimizers, schedulers, criterions, and centroids
        if not self.test_mode:

            # If using steps for training, we need to calculate training steps 
            # for each epoch based on actual number of training data instead of 
            # oversampled data number 
            print('Using steps for training.')
            self.training_data_num = len(self.data['train'].dataset)
            self.epoch_steps = int(self.training_data_num \
                                   / self.training_opt['batch_size'])

            self.scheduler_params = self.training_opt['scheduler_params']
            # Initialize main model optimizer and scheduler
            print('Initializing model optimizer.')
            self.model_optimizer, \
                self.model_optimizer_scheduler = self.init_optimizers(self.model_optim_params_list)

            # Initialize sub_model optimizer and scheduler
            if 'sub_data' in self.data:
                self.sub_training_data_num = len(self.data['sub_data'][0][0].dataset)
                self.sub_epoch_steps = int(self.sub_training_data_num / self.training_opt['batch_size'])
                print(
                    f"Sub-data training: {self.sub_training_data_num} samples, {self.sub_epoch_steps} steps per epoch.")
                self.sub_model_optimizer, self.sub_model_optimizer_scheduler = self.init_sub_optimizers(
                    self.sub_model_optim_params_list)

            self.init_criterions()
            if self.memory['init_centroids']:
                self.criterions['FeatureLoss'].centroids.data = \
                    self.centroids_cal(self.data['train_plain'])

            # Set up log file
            self.log_file = os.path.join(self.training_opt['log_dir'], 'log.txt')
            if os.path.isfile(self.log_file):
                os.remove(self.log_file)
            self.logger.log_cfg(self.config)
        else:
            if 'KNNClassifier' in self.config['networks']['classifier']['def_file']:
                self.load_model()
                if not self.networks['classifier'].initialized:
                    cfeats = self.get_knncentroids()
                    print('===> Saving features to %s' %
                          os.path.join(self.training_opt['log_dir'], 'cfeats.pkl'))
                    with open(os.path.join(self.training_opt['log_dir'], 'cfeats.pkl'), 'wb') as f:
                        pickle.dump(cfeats, f)
                    self.networks['classifier'].update(cfeats)
            self.log_file = None

    def init_models(self, optimizer=True):
        networks_defs = self.config['networks']
        self.networks = {}
        self.sub_networks = [{} for _ in range(self.args.k_size)]
        self.model_optim_params_list = []
        self.sub_model_optim_params_list = [[] for _ in range(self.args.k_size)]

        print("Using", torch.cuda.device_count(), "GPUs.")

        for key, val in networks_defs.items():

            # Networks
            def_file = val['def_file']
            # model_args = list(val['params'].values())
            # model_args.append(self.test_mode)
            model_args = val['params']
            model_args.update({'test': self.test_mode})

            optim_params = val['optim_params']

            ### Main model initialization
            self.networks[key] = source_import(def_file).create_model(**model_args)
            if 'KNNClassifier' in type(self.networks[key]).__name__:
                # Put the KNN classifier on one single GPU
                self.networks[key] = self.networks[key].cuda()
            else:
                self.networks[key] = nn.DataParallel(self.networks[key]).cuda()

            if 'fix' in val and val['fix']:
                print('Freezing feature weights except for self attention weights (if exist).')
                for param_name, param in self.networks[key].named_parameters():
                    # Freeze all parameters except self attention parameters
                    if 'selfatt' not in param_name and 'fc' not in param_name:
                        param.requires_grad = False
                    # print('  | ', param_name, param.requires_grad)

            # Optimizer list
            self.model_optim_params_list.append({'params': self.networks[key].parameters(),
                                                 'lr': optim_params['lr'],
                                                 'momentum': optim_params['momentum'],
                                                 'weight_decay': optim_params['weight_decay']})

            ### Sub_model initialization
            if 'sub_data' in self.data:
                for i in range(self.args.k_size):
                    time.sleep(0.25)
                    print(f"Sub_model {i} initialization")
                    self.sub_networks[i][key] = source_import(def_file).create_model(**model_args)
                    if 'KNNClassifier' in type(self.sub_networks[i][key]).__name__:
                        self.sub_networks[i][key] = self.sub_networks[i][key].cuda()
                    else:
                        self.sub_networks[i][key] = nn.DataParallel(self.sub_networks[i][key]).cuda()

                    if 'fix' in val and val['fix']:
                        print('Freezing feature weights in sub model.')
                        for param_name, param in self.sub_networks[i][key].named_parameters():
                            if 'selfatt' not in param_name and 'fc' not in param_name:
                                param.requires_grad = False

                    self.sub_model_optim_params_list[i].append({
                        'params': self.sub_networks[i][key].parameters(),
                        'lr': optim_params['lr'],
                        'momentum': optim_params['momentum'],
                        'weight_decay': optim_params['weight_decay']
                    })

    def init_criterions(self):
        criterion_defs = self.config['criterions']
        self.criterions = {}
        self.criterion_weights = {}

        for key, val in criterion_defs.items():
            def_file = val['def_file']
            if key == 'SubLoss':
                self.criterions[key] = source_import(def_file).create_loss().to(self.device)
                continue

            loss_args = list(val['loss_params'].values())
            if 'CDBSoftmaxLoss' in def_file:
                self.is_cdb = True
                self.criterions[key] = source_import(def_file).create_loss(self.class_difficulty, loss_args).to(
                    self.device)
            else:
                self.criterions[key] = source_import(def_file).create_loss(*loss_args).to(self.device)
            self.criterion_weights[key] = val['weight']

            if val['optim_params']:
                print('Initializing criterion optimizer.')
                optim_params = val['optim_params']
                optim_params = [{'params': self.criterions[key].parameters(),
                                 'lr': optim_params['lr'],
                                 'momentum': optim_params['momentum'],
                                 'weight_decay': optim_params['weight_decay']}]
                # Initialize criterion optimizer and scheduler
                self.criterion_optimizer, \
                    self.criterion_optimizer_scheduler = self.init_optimizers(optim_params)
            else:
                self.criterion_optimizer = None

    def init_optimizers(self, optim_params):
        optimizer = optim.SGD(optim_params)
        if self.config['coslr']:
            print("===> Using coslr eta_min={}".format(self.config['endlr']))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, self.training_opt['num_epochs'], eta_min=self.config['endlr'])
        else:
            scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                                       milestones=self.scheduler_params['milestones'],
                                                       gamma=self.scheduler_params['gamma'])
        return optimizer, scheduler

    def init_sub_optimizers(self, optim_params):
        sub_optimizer = []
        sub_scheduler = []
        print(self.scheduler_params)
        for i in range(self.args.k_size):
            sub_optimizer.append(optim.SGD(optim_params[i]))
            if self.config['coslr']:
                sub_scheduler.append(
                    torch.optim.lr_scheduler.CosineAnnealingLR(sub_optimizer[i], self.training_opt['num_epochs'],
                                                               eta_min=self.config['endlr']))
            else:
                sub_scheduler.append(optim.lr_scheduler.MultiStepLR(sub_optimizer[i],
                                                                    milestones=self.scheduler_params['milestones'],
                                                                    gamma=self.scheduler_params['gamma']))
        return sub_optimizer, sub_scheduler

    def batch_forward(self, inputs, labels=None, centroids=False, feature_ext=False, phase='train'):
        '''
        This is a general single batch running function.
        '''

        # Calculate Features
        self.features, self.feature_maps = self.networks['feat_model'](inputs)

        # If not just extracting features, calculate logits
        if not feature_ext:

            # During training, calculate centroids if needed to
            if phase != 'test':
                if centroids and 'FeatureLoss' in self.criterions.keys():
                    self.centroids = self.criterions['FeatureLoss'].centroids.data
                    torch.cat([self.centroids] * self.num_gpus)
                else:
                    self.centroids = None

            if self.centroids is not None:
                centroids_ = torch.cat([self.centroids] * self.num_gpus)
            else:
                centroids_ = self.centroids

            # Calculate logits with classifier
            self.logits, self.direct_memory_feature = self.networks['classifier'](self.features, centroids_)

    def batch_backward(self):
        # Zero out optimizer gradients
        self.model_optimizer.zero_grad()
        if self.criterion_optimizer:
            self.criterion_optimizer.zero_grad()
        # Back-propagation from loss outputs
        self.loss.backward()
        # Step optimizers
        self.model_optimizer.step()
        if self.criterion_optimizer:
            self.criterion_optimizer.step()

    def batch_loss(self, labels):
        self.loss = 0
        self.minibatch_val_samples_logits = torch.empty((0, self.training_opt['num_classes'])).cuda()
        for i in range(len(labels)):
            self.minibatch_val_samples_logits = torch.cat(
                (self.minibatch_val_samples_logits, self.sub_val_indexes_logits[int(labels[i])].unsqueeze(0)), dim=0)

        # First, apply performance loss
        if 'PerformanceLoss' in self.criterions.keys():
            self.loss_perf = torch.mean(self.criterions['PerformanceLoss'](self.logits, labels))
            self.sub_loss_perf = torch.mean(
                self.criterions['PerformanceLoss'](self.minibatch_val_samples_logits, labels))
            self.loss_perf = self.args.alpha * self.loss_perf + (1 - self.args.alpha) * self.loss_perf
            self.loss_perf *= self.criterion_weights['PerformanceLoss']
            self.loss += self.loss_perf

        # Apply loss on features if set up
        if 'FeatureLoss' in self.criterions.keys():
            self.loss_feat = torch.mean(self.criterions['FeatureLoss'](self.features, labels))
            self.sub_loss_feat = torch.mean(self.criterions['FeatureLoss'](self.minibatch_val_samples_logits, labels))
            self.loss_feat = self.args.alpha * self.loss_feat + (1 - self.args.alpha) * self.loss_feat
            self.loss_feat = self.loss_feat * self.criterion_weights['FeatureLoss']
            # Add feature loss to total loss
            self.loss += self.loss_feat

    def shuffle_batch(self, x, y):
        index = torch.randperm(x.size(0))
        x = x[index]
        y = y[index]
        return x, y

    def train(self):
        # When training the network
        print_str = ['Phase: train']
        print_write(print_str, self.log_file)
        time.sleep(0.25)

        print_write(['Do shuffle??? --- ', self.do_shuffle], self.log_file)

        # Initialize best model
        best_model_weights = {}
        best_model_weights['feat_model'] = copy.deepcopy(self.networks['feat_model'].state_dict())
        best_model_weights['classifier'] = copy.deepcopy(self.networks['classifier'].state_dict())
        best_acc = 0.0
        best_Head_acc = 0.0
        best_Medium_acc = 0.0
        best_Tail_acc = 0.0
        best_epoch = 0
        # best_centroids = self.centroids

        # Initialize best sub-model
        best_sub_model_weights = [{} for i in range(self.args.k_size)]
        best_sub_acc = 0.0
        best_sub_epoch = 0

        end_epoch = self.training_opt['num_epochs']

        # Loop over epochs
        for epoch in range(1, end_epoch + 1):
            for model in self.networks.values():
                model.train()

            if 'sub_data' in self.data:
                for i in range(self.args.k_size):
                    for sub_model in self.sub_networks[i].values():
                        sub_model.train()

            print("Epoch：{}====================================================".format(epoch))
            torch.cuda.empty_cache()

            # Set model modes and set scheduler
            # In training, step optimizer scheduler and set model to train() 
            self.model_optimizer_scheduler.step()
            if self.criterion_optimizer:
                self.criterion_optimizer_scheduler.step()

            for i in range(self.args.k_size):
                self.sub_model_optimizer_scheduler[i].step()

            ### train sub_model
            if 'sub_data' in self.data:
                sub_total_preds = [[] for _ in range(self.args.k_size)]
                sub_total_labels = [[] for _ in range(self.args.k_size)]
                sub_total_indexes = [[] for _ in range(self.args.k_size)]
                self.sub_features = [[] for _ in range(self.args.k_size)]
                self.sub_features_maps = [[] for _ in range(self.args.k_size)]
                self.sub_logits = [[] for _ in range(self.args.k_size)]
                self.sub_direct_memory_feature = [[] for _ in range(self.args.k_size)]
                # self.sub_loss = [0 for _ in range(self.args.k_size)]

                for i in range(self.args.k_size):
                    for step, (sub_inputs, sub_labels, indexes) in enumerate(self.data['sub_data'][0][i]):
                        if step % self.training_opt['display_step'] == 0:
                            print(
                                "Epoch: [%d/%d]  model: sub_[%d/%d]  Step: [%3d/%3d]" % (
                                    epoch, self.training_opt['num_epochs'], (i + 1), self.args.k_size,
                                    step, self.sub_epoch_steps))
                        if step == self.sub_epoch_steps:
                            break
                        if self.do_shuffle:
                            sub_inputs, sub_labels = self.shuffle_batch(sub_inputs, sub_labels)
                        sub_inputs, sub_labels = sub_inputs.cuda(), sub_labels.cuda()

                        with torch.set_grad_enabled(True):

                            self.sub_features[i], self.sub_features_maps[i] = self.sub_networks[i][
                                'feat_model'](sub_inputs)
                            self.sub_logits[i], self.sub_direct_memory_feature[i] = self.sub_networks[i][
                                'classifier'](self.sub_features[i])
                            # print(type(self.sub_logits[i]))
                            sub_loss = torch.mean(
                                self.criterions['SubLoss'](self.sub_logits[i], sub_labels))
                            self.sub_loss = 0
                            self.sub_loss += sub_loss

                            self.sub_model_optimizer[i].zero_grad()
                            self.sub_loss.backward()
                            self.sub_model_optimizer[i].step()

                        _, sub_preds = torch.max(self.sub_logits[i], 1)
                        sub_total_preds[i].append(torch2numpy(sub_preds))
                        sub_total_labels[i].append(torch2numpy(sub_labels))
                        sub_total_indexes[i].append(torch2numpy(indexes))

            ### cal_val_samples_logits for DHL
            self.cal_val_samples_logits()
            # Iterate over dataset
            total_preds = []
            total_labels = []

            # train main model
            for step, (inputs, labels, indexes) in enumerate(self.data['train']):
                # Break when step equal to epoch step
                if step == self.epoch_steps:
                    break
                if self.do_shuffle:
                    inputs, labels = self.shuffle_batch(inputs, labels)
                inputs, labels = inputs.cuda(), labels.cuda()

                # If on training phase, enable gradients
                with torch.set_grad_enabled(True):

                    # If training, forward with loss, and no top 5 accuracy calculation
                    self.batch_forward(inputs, labels,
                                       centroids=self.memory['centroids'],
                                       phase='train')
                    self.batch_loss(labels)
                    self.batch_backward()

                    # Tracking predictions
                    _, preds = torch.max(self.logits, 1)
                    total_preds.append(torch2numpy(preds))
                    total_labels.append(torch2numpy(labels))

                    # Output minibatch training results
                    if step % self.training_opt['display_step'] == 0:
                        minibatch_loss_feat = self.loss_feat.item() \
                            if 'FeatureLoss' in self.criterions.keys() else None
                        minibatch_loss_perf = self.loss_perf.item() \
                            if 'PerformanceLoss' in self.criterions else None
                        minibatch_loss_total = self.loss.item()
                        minibatch_acc = mic_acc_cal(preds, labels)

                        print_str = ['Epoch: [%d/%d] '
                                     % (epoch, self.training_opt['num_epochs']),
                                     'model: main ',
                                     'Step: [%3d/%3d] '
                                     % (step, self.epoch_steps),
                                     'Minibatch_loss_feature: %.4f '
                                     % (minibatch_loss_feat) if minibatch_loss_feat else '',
                                     'Minibatch_loss_performance: %.4f '
                                     % (minibatch_loss_perf) if minibatch_loss_perf else '',
                                     'Minibatch_accuracy_micro: %.4f '
                                     % (minibatch_acc)]
                        print_write(print_str, self.log_file)

                # Update priority weights if using PrioritizedSampler
                # if self.training_opt['sampler'] and \
                #    self.training_opt['sampler']['type'] == 'PrioritizedSampler':
                if hasattr(self.data['train'].sampler, 'update_weights'):
                    if hasattr(self.data['train'].sampler, 'ptype'):
                        ptype = self.data['train'].sampler.ptype
                    else:
                        ptype = 'score'
                    ws = get_priority(ptype, self.logits.detach(), labels)
                    # ws = logits2score(self.logits.detach(), labels)
                    inlist = [indexes.cpu().numpy(), ws]
                    if self.training_opt['sampler']['type'] in ['ClassPrioritySampler']:
                        inlist.append(labels.cpu().numpy())
                    self.data['train'].sampler.update_weights(*inlist)
                    # self.data['train'].sampler.update_weights(indexes.cpu().numpy(), ws)

            if hasattr(self.data['train'].sampler, 'get_weights'):
                self.logger.log_ws(epoch, self.data['train'].sampler.get_weights())
            if hasattr(self.data['train'].sampler, 'reset_weights'):
                self.data['train'].sampler.reset_weights(epoch)

            # After every epoch, validation
            rsls = {'epoch': epoch}
            rsls_train = self.eval_with_preds(total_preds, total_labels)
            rsls_eval = self.eval(phase='val')
            rsls.update(rsls_train)
            rsls.update(rsls_eval)

            # Reset class weights for sampling if pri_mode is valid
            if hasattr(self.data['train'].sampler, 'reset_priority'):
                ws = get_priority(self.data['train'].sampler.ptype,
                                  self.total_logits.detach(),
                                  self.total_labels)
                self.data['train'].sampler.reset_priority(ws, self.total_labels.cpu().numpy())

            # Log results
            self.logger.log_acc(rsls)

            # Under validation, the best model need to be updated
            if self.eval_acc_mic_top1 > best_acc:
                best_epoch = epoch
                best_acc = self.eval_acc_mic_top1
                best_Head_acc = self.many_acc_top1
                best_Medium_acc = self.median_acc_top1
                best_Tail_acc = self.low_acc_top1
                best_centroids = self.centroids
                best_model_weights['feat_model'] = copy.deepcopy(self.networks['feat_model'].state_dict())
                best_model_weights['classifier'] = copy.deepcopy(self.networks['classifier'].state_dict())

            print('===> Saving checkpoint')
            self.save_latest(epoch)

        print()
        print('Training Complete.')

        print_str = ['Best validation accuracy is %.4f at epoch %d  head_acc:%.4f  medium_acc:%.4f  tail_acc:%.4f' % (
            best_acc, best_epoch, best_Head_acc, best_Medium_acc, best_Tail_acc)]
        print_write(print_str, self.log_file)
        # Save the best model and best centroids if calculated
        self.save_model(epoch, best_epoch, best_model_weights, best_acc, centroids=best_centroids)

        # Test on the test set
        self.reset_model(best_model_weights)
        self.eval('test' if 'test' in self.data else 'val')
        print('Done')

    def eval_with_preds(self, preds, labels):
        # Count the number of examples
        n_total = sum([len(p) for p in preds])

        # Split the examples into normal and mixup
        normal_preds, normal_labels = [], []
        mixup_preds, mixup_labels1, mixup_labels2, mixup_ws = [], [], [], []
        for p, l in zip(preds, labels):
            if isinstance(l, tuple):
                mixup_preds.append(p)
                mixup_labels1.append(l[0])
                mixup_labels2.append(l[1])
                mixup_ws.append(l[2] * np.ones_like(l[0]))
            else:
                normal_preds.append(p)
                normal_labels.append(l)

        # Calculate normal prediction accuracy
        rsl = {'train_all': 0., 'train_many': 0., 'train_median': 0., 'train_low': 0.}
        if len(normal_preds) > 0:
            normal_preds, normal_labels = list(map(np.concatenate, [normal_preds, normal_labels]))
            n_top1 = mic_acc_cal(normal_preds, normal_labels)
            n_top1_many, \
                n_top1_median, \
                n_top1_low, = shot_acc(normal_preds, normal_labels, self.data['train'])
            rsl['train_all'] += len(normal_preds) / n_total * n_top1
            rsl['train_many'] += len(normal_preds) / n_total * n_top1_many
            rsl['train_median'] += len(normal_preds) / n_total * n_top1_median
            rsl['train_low'] += len(normal_preds) / n_total * n_top1_low

        # Calculate mixup prediction accuracy
        if len(mixup_preds) > 0:
            mixup_preds, mixup_labels, mixup_ws = \
                list(map(np.concatenate, [mixup_preds * 2, mixup_labels1 + mixup_labels2, mixup_ws]))
            mixup_ws = np.concatenate([mixup_ws, 1 - mixup_ws])
            n_top1 = weighted_mic_acc_cal(mixup_preds, mixup_labels, mixup_ws)
            n_top1_many, \
                n_top1_median, \
                n_top1_low, = weighted_shot_acc(mixup_preds, mixup_labels, mixup_ws, self.data['train'])
            rsl['train_all'] += len(mixup_preds) / 2 / n_total * n_top1
            rsl['train_many'] += len(mixup_preds) / 2 / n_total * n_top1_many
            rsl['train_median'] += len(mixup_preds) / 2 / n_total * n_top1_median
            rsl['train_low'] += len(mixup_preds) / 2 / n_total * n_top1_low

        # Top-1 accuracy and additional string
        print_str = ['\n Training acc Top1: %.4f \n' % (rsl['train_all']),
                     'Many_top1: %.4f' % (rsl['train_many']),
                     'Median_top1: %.4f' % (rsl['train_median']),
                     'Low_top1: %.4f' % (rsl['train_low']),
                     '\n']
        print_write(print_str, self.log_file)

        return rsl

    def eval(self, phase='val', openset=False, save_feat=False):

        print_str = ['Phase: %s' % (phase)]
        print_write(print_str, self.log_file)
        time.sleep(0.1)

        if openset:
            print('Under openset test mode. Open threshold is %.1f'
                  % self.training_opt['open_threshold'])

        torch.cuda.empty_cache()

        # In validation or testing mode, set model to eval() and initialize running loss/correct
        for model in self.networks.values():
            model.eval()
        if 'sub_data' in self.data:
            for i in range(self.args.k_size):
                for sub_model in self.sub_networks[i].values():
                    sub_model.eval()

        self.total_logits = torch.empty((0, self.training_opt['num_classes'])).cuda()
        self.total_labels = torch.empty(0, dtype=torch.long).cuda()
        self.total_paths = np.empty(0)

        get_feat_only = save_feat
        feats_all, labels_all, idxs_all, logits_all = [], [], [], []
        featmaps_all = []
        # Iterate over dataset
        for inputs, labels, paths in tqdm(self.data[phase]):
            inputs, labels = inputs.cuda(), labels.cuda()

            # If on training phase, enable gradients
            with torch.set_grad_enabled(False):

                # In validation or testing
                self.batch_forward(inputs, labels,
                                   centroids=self.memory['centroids'],
                                   phase=phase)
                if not get_feat_only:
                    self.total_logits = torch.cat((self.total_logits, self.logits))
                    self.total_labels = torch.cat((self.total_labels, labels))
                    self.total_paths = np.concatenate((self.total_paths, paths))

                if get_feat_only:
                    logits_all.append(self.logits.cpu().numpy())
                    feats_all.append(self.features.cpu().numpy())
                    labels_all.append(labels.cpu().numpy())
                    idxs_all.append(paths.numpy())

        if get_feat_only:
            typ = 'feat'
            if phase == 'train_plain':
                name = 'train{}_all.pkl'.format(typ)
            elif phase == 'test':
                name = 'test{}_all.pkl'.format(typ)
            elif phase == 'val':
                name = 'val{}_all.pkl'.format(typ)

            fname = os.path.join(self.training_opt['log_dir'], name)
            print('===> Saving feats to ' + fname)
            with open(fname, 'wb') as f:
                pickle.dump({
                    'feats': np.concatenate(feats_all),
                    'labels': np.concatenate(labels_all),
                    'idxs': np.concatenate(idxs_all),
                },
                    f, protocol=4)
            return
        probs, preds = F.softmax(self.total_logits.detach(), dim=1).max(dim=1)

        if openset:
            preds[probs < self.training_opt['open_threshold']] = -1
            self.openset_acc = mic_acc_cal(preds[self.total_labels == -1],
                                           self.total_labels[self.total_labels == -1])
            print('\n\nOpenset Accuracy: %.4f' % self.openset_acc)

        # Calculate the overall accuracy and F measurement
        self.eval_acc_mic_top1 = mic_acc_cal(preds[self.total_labels != -1],
                                             self.total_labels[self.total_labels != -1])
        self.eval_f_measure = F_measure(preds, self.total_labels, openset=openset,
                                        theta=self.training_opt['open_threshold'])
        self.many_acc_top1, \
            self.median_acc_top1, \
            self.low_acc_top1, \
            self.cls_accs = shot_acc(preds[self.total_labels != -1],
                                     self.total_labels[self.total_labels != -1],
                                     self.data['train'],
                                     acc_per_cls=True)

        # Top-1 accuracy and additional string
        print_str = ['\n\n',
                     'Phase: %s'
                     % (phase),
                     '\n\n',
                     'Evaluation_accuracy_micro_top1: %.4f'
                     % (self.eval_acc_mic_top1),
                     '\n',
                     'Averaged F-measure: %.4f'
                     % (self.eval_f_measure),
                     '\n',
                     'Many_shot_accuracy_top1: %.4f'
                     % (self.many_acc_top1),
                     'Median_shot_accuracy_top1: %.4f'
                     % (self.median_acc_top1),
                     'Low_shot_accuracy_top1: %.4f'
                     % (self.low_acc_top1),
                     '\n']

        rsl = {phase + '_all': self.eval_acc_mic_top1,
               phase + '_many': self.many_acc_top1,
               phase + '_median': self.median_acc_top1,
               phase + '_low': self.low_acc_top1,
               phase + '_fscore': self.eval_f_measure}

        ## cal sub_models each val samples logits, for ACVM
        print("caling sub_models cls accuracy...")
        if phase == 'val':
            self.sub_val_total_logits = torch.empty((0, self.training_opt['num_classes'])).cuda()
            self.sub_val_total_labels = torch.empty(0, dtype=torch.long).cuda()
            for i in range(self.args.k_size):
                for step, (sub_val_inputs, sub_val_labels, val_indexes) in enumerate(self.data['sub_data'][1][i]):
                    sub_val_inputs, sub_val_labels = sub_val_inputs.cuda(), sub_val_labels.cuda()
                    with torch.set_grad_enabled(False):
                        sub_val_features, sub_cal_features_maps = self.sub_networks[i]['feat_model'](sub_val_inputs);
                        sub_val_logits, sub_val_direct_memory_features = self.sub_networks[i]['classifier'](
                            sub_val_features)
                        self.sub_val_total_logits = torch.cat((self.sub_val_total_logits, sub_val_logits))
                        self.sub_val_total_labels = torch.cat((self.sub_val_total_labels, sub_val_labels))

            val_probs, val_preds = F.softmax(self.sub_val_total_logits.detach(), dim=1).max(dim=1)
            _, _, _, self.sub_cls_accs = shot_acc(val_preds[self.sub_val_total_labels != -1],
                                                  self.sub_val_total_labels[self.sub_val_total_labels != -1],
                                                  self.data['train'], acc_per_cls=True)

        if phase == 'val':
            print_write(print_str, self.log_file)
            if self.is_cdb:
                self.class_difficulty = 1 - np.array(self.sub_cls_accs)  ## update class-wise difficulty
                self.init_criterions()
        else:
            acc_str = ["{:.1f} \t {:.1f} \t {:.1f} \t {:.1f}".format(
                self.many_acc_top1 * 100,
                self.median_acc_top1 * 100,
                self.low_acc_top1 * 100,
                self.eval_acc_mic_top1 * 100)]
            if self.log_file is not None and os.path.exists(self.log_file):
                print_write(print_str, self.log_file)
                print_write(acc_str, self.log_file)
            else:
                print(*print_str)
                print(*acc_str)

        if phase == 'test':
            with open(os.path.join(self.training_opt['log_dir'], 'cls_accs.pkl'), 'wb') as f:
                pickle.dump(self.cls_accs, f)
        return rsl

    def centroids_cal(self, data, save_all=False):

        centroids = torch.zeros(self.training_opt['num_classes'],
                                self.training_opt['feature_dim']).cuda()

        print('Calculating centroids.')

        torch.cuda.empty_cache()
        for model in self.networks.values():
            model.eval()

        feats_all, labels_all, idxs_all = [], [], []

        # Calculate initial centroids only on training data.
        with torch.set_grad_enabled(False):
            for inputs, labels, idxs in tqdm(data):
                inputs, labels = inputs.cuda(), labels.cuda()

                # Calculate Features of each training data
                self.batch_forward(inputs, feature_ext=True)
                # Add all calculated features to center tensor
                for i in range(len(labels)):
                    label = labels[i]
                    centroids[label] += self.features[i]
                # Save features if requried
                if save_all:
                    feats_all.append(self.features.cpu().numpy())
                    labels_all.append(labels.cpu().numpy())
                    idxs_all.append(idxs.numpy())

        if save_all:
            fname = os.path.join(self.training_opt['log_dir'], 'feats_all.pkl')
            with open(fname, 'wb') as f:
                pickle.dump({'feats': np.concatenate(feats_all),
                             'labels': np.concatenate(labels_all),
                             'idxs': np.concatenate(idxs_all)},
                            f)
        # Average summed features with class count
        centroids /= torch.tensor(class_count(data)).float().unsqueeze(1).cuda()

        return centroids

    def get_knncentroids(self):
        datakey = 'train_plain'
        assert datakey in self.data

        print('===> Calculating KNN centroids.')

        torch.cuda.empty_cache()
        for model in self.networks.values():
            model.eval()

        feats_all, labels_all = [], []

        # Calculate initial centroids only on training data.
        with torch.set_grad_enabled(False):
            for inputs, labels, idxs in tqdm(self.data[datakey]):
                inputs, labels = inputs.cuda(), labels.cuda()

                # Calculate Features of each training data
                self.batch_forward(inputs, feature_ext=True)

                feats_all.append(self.features.cpu().numpy())
                labels_all.append(labels.cpu().numpy())

        feats = np.concatenate(feats_all)
        labels = np.concatenate(labels_all)

        featmean = feats.mean(axis=0)

        def get_centroids(feats_, labels_):
            centroids = []
            for i in np.unique(labels_):
                centroids.append(np.mean(feats_[labels_ == i], axis=0))
            return np.stack(centroids)

        # Get unnormalized centorids
        un_centers = get_centroids(feats, labels)

        # Get l2n centorids
        l2n_feats = torch.Tensor(feats.copy())
        norm_l2n = torch.norm(l2n_feats, 2, 1, keepdim=True)
        l2n_feats = l2n_feats / norm_l2n
        l2n_centers = get_centroids(l2n_feats.numpy(), labels)

        # Get cl2n centorids
        cl2n_feats = torch.Tensor(feats.copy())
        cl2n_feats = cl2n_feats - torch.Tensor(featmean)
        norm_cl2n = torch.norm(cl2n_feats, 2, 1, keepdim=True)
        cl2n_feats = cl2n_feats / norm_cl2n
        cl2n_centers = get_centroids(cl2n_feats.numpy(), labels)

        return {'mean': featmean,
                'uncs': un_centers,
                'l2ncs': l2n_centers,
                'cl2ncs': cl2n_centers}

    def reset_model(self, model_state):
        for key, model in self.networks.items():
            weights = model_state[key]
            weights = {k: weights[k] for k in weights if k in model.state_dict()}
            model.load_state_dict(weights)

    def load_model(self, model_dir=None):
        model_dir = self.training_opt['log_dir'] if model_dir is None else model_dir
        if not model_dir.endswith('.pth'):
            model_dir = os.path.join(model_dir, 'final_model_checkpoint.pth')

        print('Validation on the best model.')
        print('Loading model from %s' % (model_dir))

        checkpoint = torch.load(model_dir)
        model_state = checkpoint['state_dict_best']

        self.centroids = checkpoint['centroids'] if 'centroids' in checkpoint else None

        for key, model in self.networks.items():
            # if not self.test_mode and key == 'classifier':
            if not self.test_mode and \
                    'DotProductClassifier' in self.config['networks'][key]['def_file']:
                # Skip classifier initialization 
                print('Skiping classifier initialization')
                continue
            weights = model_state[key]
            weights = {k: weights[k] for k in weights if k in model.state_dict()}
            x = model.state_dict()
            x.update(weights)
            model.load_state_dict(x)

    def save_latest(self, epoch):
        model_weights = {}
        model_weights['feat_model'] = copy.deepcopy(self.networks['feat_model'].state_dict())
        model_weights['classifier'] = copy.deepcopy(self.networks['classifier'].state_dict())

        model_states = {
            'epoch': epoch,
            'state_dict': model_weights
        }

        model_dir = os.path.join(self.training_opt['log_dir'],
                                 'latest_model_checkpoint.pth')
        torch.save(model_states, model_dir)

    def save_model(self, epoch, best_epoch, best_model_weights, best_acc, centroids=None):

        model_states = {'epoch': epoch,
                        'best_epoch': best_epoch,
                        'state_dict_best': best_model_weights,
                        'best_acc': best_acc,
                        'centroids': centroids}

        model_dir = os.path.join(self.training_opt['log_dir'],
                                 'final_model_checkpoint.pth')

        torch.save(model_states, model_dir)

    def output_logits(self, openset=False):
        filename = os.path.join(self.training_opt['log_dir'],
                                'logits_%s' % ('open' if openset else 'close'))
        print("Saving total logits to: %s.npz" % filename)
        np.savez(filename,
                 logits=self.total_logits.detach().cpu().numpy(),
                 labels=self.total_labels.detach().cpu().numpy(),
                 paths=self.total_paths)

    def cal_val_samples_logits(self):
        print("caling_val_samples_logits...")
        self.sub_val_indexes_logits = {}
        # self.sub_val_indexes_labels = {}
        for i in range(self.args.k_size):
            for step, (sub_val_inputs, sub_val_labels, val_indexes) in enumerate(self.data['sub_data'][1][i]):
                sub_val_inputs, sub_val_labels = sub_val_inputs.cuda(), sub_val_labels.cuda()
                with torch.set_grad_enabled(False):
                    sub_val_features, sub_cal_features_map = self.sub_networks[i]['feat_model'](sub_val_inputs)
                    sub_val_logits, sub_val_direct_memory_features = self.sub_networks[i]['classifier'](
                        sub_val_features)

                    for j in range(len(val_indexes)):
                        self.sub_val_indexes_logits[int(val_indexes[j])] = sub_val_logits[j]
                        # self.sub_val_indexes_labels[int(val_indexes[j])] = sub_val_labels[j]
