import os
import random
from datetime import datetime

import pandas as pd
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader
import sys
import argparse
from torchvision import transforms
from models import *
from losses import *
from data import *
from utils import *


def train_k_models(model, trainloader, optimizer, scheduler, k_loss, args):
    for i in range(args.k_size):
        model[i].train()
        for batch_i, (train_images, train_labels) in enumerate(trainloader[i]):
            train_images = Variable(train_images.cuda(), requires_grad=True)
            train_labels = Variable(train_labels.type(torch.cuda.LongTensor), requires_grad=False)
            optimizer[i].zero_grad()
            out = model[i](train_images)
            train_loss = k_loss(out, train_labels)
            train_loss = torch.mean(train_loss)
            train_loss.backward()
            optimizer[i].step()
        scheduler[i].step()


def train_main_model(model, trainloader, optimizer, scheduler, loss, samples_prec_label, samples_prec_prob, epoch,
                     args):
    epoch_main_loss = 0
    epoch_sub_loss = 0
    epoch_train_loss = 0
    total_train_samples = 0
    print('main_loss_weight:{}'.format(args.alpha))
    model.train()
    for batch_i, (train_images, train_labels, train_indices) in enumerate(trainloader):
        sub_out = []
        train_images = Variable(train_images.cuda(), requires_grad=False)
        train_labels = Variable(train_labels.type(torch.cuda.LongTensor), requires_grad=False)
        optimizer.zero_grad()
        main_out = model(train_images)
        main_loss = loss(main_out, train_labels)
        for i in range(len(main_loss)):
            sub_out.append(samples_prec_prob[int(train_indices[i])])
        sub_out = torch.stack(sub_out)
        sub_loss = loss(sub_out, train_labels)
        train_loss = args.alpha * main_loss + (1 - args.alpha) * sub_loss
        epoch_main_loss += torch.sum(main_loss).item()
        epoch_sub_loss += torch.sum(sub_loss).item()
        epoch_train_loss += torch.sum(train_loss).item()
        total_train_samples += len(train_loss)
        train_loss = torch.mean(train_loss)
        train_loss.backward()
        optimizer.step()
    scheduler.step()
    return epoch_main_loss / total_train_samples, epoch_sub_loss / total_train_samples, epoch_train_loss / total_train_samples


def train(model, k_models, dataloader, k_dataloaders, args, class_wise_freq):
    main_params_dict = dict(model.named_parameters())
    k_params_dict = []
    for i in range(args.k_size):
        k_params_dict.append(dict(k_models[i].named_parameters()))

    main_params = []
    for key, value in main_params_dict.items():
        if key == 'module.linear.bias':
            main_params += [{'params': value, 'weight_decay': 0}]
        else:
            main_params += [{'params': value, 'weight_decay': 5e-4}]

    k_params = [[] for i in range(args.k_size)]
    for i in range(args.k_size):
        for key, value in k_params_dict[i].items():
            if key == 'module.linear.bias':
                k_params[i] += [{'params': value, 'weight_decay': 0}]
            else:
                k_params[i] += [{'params': value, 'weight_decay': 5e-4}]

    main_optimizer = torch.optim.SGD(main_params, lr=0.1, momentum=0.9)
    k_optimizer = []
    for i in range(args.k_size):
        k_optimizer.append(torch.optim.SGD(k_params[i], lr=0.1, momentum=0.9))
    main_scheduler = torch.optim.lr_scheduler.MultiStepLR(main_optimizer, milestones=[160, 180], gamma=0.01)
    k_scheduler = []
    for i in range(args.k_size):
        k_scheduler.append(torch.optim.lr_scheduler.MultiStepLR(k_optimizer[i], milestones=[160, 180], gamma=0.01))

    main_loss = chooes_loss(args.loss_type, args, class_wise_freq)
    k_loss = chooes_loss(args.k_loss, args, class_wise_freq)

    os.makedirs(args.save_model, exist_ok=True)
    main_trainloader = dataloader['train']
    k_trainloader = []
    for i in range(args.k_size):
        k_trainloader.append(k_dataloaders[i]['train'])
    best_val_accuracy = 0

    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file_url = f'./output_datas/CIFAR{args.class_num}-{args.imbalance}_k-{args.k_size}_alpha-{args.alpha}_{current_time}.xlsx'
    df = pd.DataFrame(
        columns=['epoch', 'train_classes_accuracy', 'val_classes_accuracy', 'main_loss', 'sub_loss', 'train_loss',
                 'accuracy',
                 'weights'])
    df.to_excel(output_file_url, index=False)

    for epoch in range(args.max_epochs):

        train_k_models(k_models, k_trainloader, k_optimizer, k_scheduler, k_loss, args)
        samples_prec_label, samples_prec_prob = cal_samples_prec(k_models, k_dataloaders, args)

        output_main_loss, output_sub_loss, output_train_loss = train_main_model(model, main_trainloader, main_optimizer,
                                                                                main_scheduler,
                                                                                main_loss,
                                                                                samples_prec_label,
                                                                                samples_prec_prob, epoch, args)

        if epoch % args.validate_after_every == 0:
            class_wise_accuracy = k_validate(k_models, k_dataloaders, args)
            if args.loss_type == 'CDB-CE':
                main_loss = CDB_loss(class_difficulty=1 - class_wise_accuracy, tau=args.tau).cuda()
            if args.k_loss == 'CDB-CE':
                k_loss = CDB_loss(class_difficulty=1 - class_wise_accuracy, tau=args.tau).cuda()

            main_wise_accuracy = validate(model, dataloader, args)
            val_accuracy = main_wise_accuracy.mean()

            data = {'epoch': epoch, 'train_classes_accuracy': class_wise_accuracy,
                    'val_classes_accuracy': str(main_wise_accuracy), 'main_loss': output_main_loss,
                    'sub_loss': output_sub_loss, 'train_loss': output_train_loss,
                    'accuracy': val_accuracy,
                    'weights': str((1 - class_wise_accuracy) ** float(args.tau))}
            df = pd.DataFrame([data])
            with pd.ExcelWriter(output_file_url, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
                workbook = writer.book
                sheet = workbook['Sheet1']
                start_row = sheet.max_row
                df.to_excel(writer, index=False, header=False, startrow=start_row)

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save(model.state_dict(), os.path.join(args.save_model,
                                                            'best_cifar{}_imbalance{}.pth'.format(args.class_num,
                                                                                                  args.imbalance)))
            print('Epoch %d/%d | val_accuracy = %.4f | best_accuracy = %.4f ' % (
                epoch + 1, args.max_epochs, val_accuracy, best_val_accuracy))


def chooes_loss(loss_type, args, class_wise_freq):
    if loss_type == 'CE':
        # Cross Entropy Loss
        return torch.nn.CrossEntropyLoss(reduction='none').cuda()
    elif loss_type == 'FL':
        # Focal Loss
        return FocalLoss(gamma=args.gamma).cuda()
    elif loss_type == 'EQL':
        # Equalization Loss
        return EQLloss(args.freq_ratio, gamma=args.eql_gamma, lamda=args.eql_lambda).cuda()
    elif loss_type == 'CDB-CE':
        # CDB Loss
        return CDB_loss(class_difficulty=np.ones(args.class_num), tau=args.tau).cuda()
    elif loss_type == 'CB':
        # CDB Loss
        return CB_Softmax(samples_per_cls=class_wise_freq).cuda()
    else:
        sys.exit('Sorry. No such loss function implemented')


def cal_samples_prec(k_models, k_dataloaders, args):
    samples_prec_label = {}
    samples_prec_prob = {}

    for i in range(args.k_size):
        k_models[i].eval()
        val_loader = k_dataloaders[i]['val']
        for val_images, val_labels, val_indices in val_loader:
            val_images = val_images.cuda()
            val_labels = val_labels.type(torch.cuda.LongTensor)
            with torch.no_grad():
                out = k_models[i](val_images)
                probabilities = F.softmax(out, dim=1)
            _, val_predicted = out.max(1)
            for id in range(len(val_predicted)):
                samples_prec_label[int(val_indices[id])] = val_predicted[id]
                samples_prec_prob[int(val_indices[id])] = probabilities[id]
    return samples_prec_label, samples_prec_prob


def k_validate(k_models, k_dataloaders, args):
    val_total = 0
    val_loss = 0
    class_wise_accuracy = np.zeros(args.class_num)
    val_samples_each_classes = np.zeros(args.class_num)
    for i in range(args.k_size):
        k_models[i].eval()
        val_loader = k_dataloaders[i]['val']
        for val_images, val_labels, _ in val_loader:
            val_images = val_images.cuda()
            val_labels = val_labels.type(torch.cuda.LongTensor)
            with torch.no_grad():
                out = k_models[i](val_images)
            _, val_predicted = out.max(1)
            val_total += val_labels.size(0)
            for id in range(len(val_predicted)):
                val_samples_each_classes[int(val_labels[id])] += 1
                if val_predicted[id] == val_labels[id]:
                    class_wise_accuracy[int(val_predicted[id])] += 1
    class_wise_accuracy = class_wise_accuracy / val_samples_each_classes
    return class_wise_accuracy


def validate(model, dataloaders, args):
    model.eval()
    val_total = 0
    val_loss = 0
    class_wise_accuracy = np.zeros(args.class_num)
    valloader = dataloaders['val']
    for val_images, val_labels in valloader:
        val_images = val_images.cuda()
        val_labels = val_labels.type(torch.cuda.LongTensor)
        with torch.no_grad():
            out = model(val_images)
        _, val_predicted = out.max(1)
        val_total += val_labels.size(0)
        for id in range(len(val_predicted)):
            if val_predicted[id] == val_labels[id]:
                class_wise_accuracy[int(val_predicted[id])] += 1
    class_wise_accuracy = class_wise_accuracy / args.val_samples_per_class
    return class_wise_accuracy


def create_k_fold_data(imbalanced_train_images, imbalanced_train_labels, original_indices, args):
    train_samples = []
    train_labels = []
    train_indices = []
    val_samples = []
    val_labels = []
    val_indices = []
    kf = KFold(n_splits=args.k_size, shuffle=True)
    for fold, (train_index, val_index) in enumerate(kf.split(imbalanced_train_images)):
        print(f"Fold {fold + 1}")
        train_samples.append(imbalanced_train_images[train_index])
        train_labels.append(imbalanced_train_labels[train_index])
        train_indices.append(original_indices[train_index])
        val_samples.append(imbalanced_train_images[val_index])
        val_labels.append(imbalanced_train_labels[val_index])
        val_indices.append(original_indices[val_index])
    return train_samples, train_labels, train_indices, val_samples, val_labels, val_indices


def create_model(args):
    model = resnet.resnet32()
    model.linear = nn.Linear(in_features=64, out_features=args.class_num, bias=True)
    pi = 1 / args.class_num
    b = -np.log((1 - pi) / pi)
    model.linear.bias.data.fill_(b)
    model = nn.DataParallel(model, device_ids=range(args.n_gpus))
    model = model.cuda()
    return model


def main():
    parser = argparse.ArgumentParser(description='Input parameters for CIFAR-LT training')
    parser.add_argument('--class_num', type=int, default=100,
                        help='number of classes (100 for CIFAR100, 10 for CIFAR100)')
    parser.add_argument('--imbalance', type=int, default=200,
                        help='imbalance ratios in [200, 100, 50, 20, 10, 1(no imbalance)]')
    parser.add_argument('--loss_type', type=str, default='CDB-CE',
                        help='[CE (CrossEntropy), EQL (EqualizationLoss), FL (FocalLoss), CDB-CE (Ours)]')
    parser.add_argument('--random_seed', type=int, default=42, help='init random seed')
    parser.add_argument('--tau', type=str, default='dynamic', help='[0.5, 1, 1.5, 2, 5, dynamic]')
    parser.add_argument('--gamma', type=float, default=1, help='only if you use focal loss')
    parser.add_argument('--eql_gamma', type=float, default=0.9, help='equalization loss gamma')
    parser.add_argument('--eql_lambda', type=float, default=0.005, help='equalization loss lambda')
    parser.add_argument('--beta', type=float, default=0.9, help='CB loss beta')
    parser.add_argument('--save_model', type=str, default='./saved_model/')
    parser.add_argument('--validate_after_every', type=int, default=1, help='validate after every n epochs')
    parser.add_argument('--n_gpus', type=int, default=1, help='number of gpus to use')
    parser.add_argument('--normalize', type=bool, default=True, help='whether to normalise the weights')
    parser.add_argument('--max_epochs', type=int, default=200, help='maximum number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size for 1 gpu during training')
    parser.add_argument('--k_size', type=int, default=3, help='value of k of k-fold')
    parser.add_argument('--k_loss', type=str, default='CE', help='loss of k-fold model')
    parser.add_argument('--alpha', type=float, default=0.7, help='weight of main loss')
    parser.add_argument('--dataset', type=str, default='CIFAR100', help='[CIFAR10, CIFAR100]')
    args = parser.parse_args()
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed(args.random_seed)

    k_models = []
    for i in range(args.k_size):
        k_models.append(create_model(args))

    main_model = create_model(args)

    print('model prepared')


    train_images, train_labels = load_data(args)

    args.val_samples_per_class = 25
    sub_train_images, sub_train_labels, main_val_images, main_val_labels = sep_train_val(train_images, train_labels,
                                                                                         args)

    imbalanced_train_images, imbalanced_train_labels, original_indices = create_imbalance(sub_train_images,
                                                                                          sub_train_labels, args)

    imbalanced_train_images = imbalanced_train_images.reshape(-1, 3, 32, 32)
    main_val_images = main_val_images.reshape(-1, 3, 32, 32)

    _, class_wise_freq = np.unique(imbalanced_train_labels, return_counts=True)

    args.freq_ratio = class_wise_freq / class_wise_freq.sum()

    img_normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
    transform_train = transforms.Compose(
        [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), img_normalize])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        img_normalize,
    ])

    sub_train_images, sub_train_labels, sub_train_indices, sub_val_images, sub_val_labels, sub_val_indices = create_k_fold_data(
        imbalanced_train_images,
        imbalanced_train_labels,
        original_indices, args)

    main_train_dataset = createCIFAR(imbalanced_train_images, imbalanced_train_labels, sample_indices=original_indices,
                                     transforms=transform_train)
    main_val_dataset = createCIFAR(main_val_images, main_val_labels, sample_indices=None, transforms=transform_test)
    every_folder_train_dataset = []
    every_folder_val_dataset = []
    for i in range(args.k_size):
        every_folder_train_dataset.append(
            createCIFAR(sub_train_images[i], sub_train_labels[i], sample_indices=None, transforms=transform_train))
        every_folder_val_dataset.append(
            createCIFAR(sub_val_images[i], sub_val_labels[i], sample_indices=sub_val_indices[i],
                        transforms=transform_test))

    main_train_loader = DataLoader(main_train_dataset, shuffle=True, batch_size=args.batch_size * args.n_gpus,
                                   num_workers=8)
    main_val_loader = DataLoader(main_val_dataset, shuffle=False, batch_size=256, num_workers=8)
    main_dataloader = {'train': main_train_loader, 'val': main_val_loader}
    k_dataloaders = []
    for i in range(args.k_size):
        train_loader = DataLoader(every_folder_train_dataset[i], shuffle=True, batch_size=args.batch_size * args.n_gpus,
                                  num_workers=8)
        val_loader = DataLoader(every_folder_val_dataset[i], shuffle=False, batch_size=256, num_workers=8)
        k_dataloaders.append({'train': train_loader, 'val': val_loader})

    train(main_model, k_models, main_dataloader, k_dataloaders, args, class_wise_freq)
    print('Training Finished')


if __name__ == '__main__':
    main()
