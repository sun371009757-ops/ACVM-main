## Adaptive Combined Verification Mechanism

by Tianci Sun, Wanqiu He, Changbin Shao, Shang Zheng and Hualong Yu

This repository contains the official implementation of the paper 'ACVM: an adaptive combination validation mechanism for long-tailed image recognition'.

The code has been organized under 2 folders namely 'CIFAR-LT' and 'ImageNet-LT' that represents the 2 datasets that we have used in our paper.

### Requirements

___

The environment required to successfully implement our paper mainly needs

```
- Python >= 3.6
- PyTorch == 1.5.0
- Opencv-python == 4.1.2
- Pillow
- PyYaml
```

### Experiments on CIFAR-LT

___

```
cd ACVM-main/CIFAR-LT
```

Please download the [CIFAR] data and extract it in `./data/`.

To start training on CIFAR-LT using our ACVM, 

```
python cifar_train.py --class_num 100 --imbalance 100 --loss_type CDB-CE --tau 1.5 --n_gpus 1 --k_size 3 --alpha 0.7 --dataset CIFAR100 
```

Use `-- dataset CIFAR100` for  CIFAR100-LT. Select the amount of imbalance you want to inject in the dataset by using `-- imbalance 100`. 

To evaluate the best model on the balanced test set,

```
python cifar_test.py --saved_model_path saved_model/best_cifar100_imbalance100.pth --class_num 100 --n_gpus 1
```

Select the appropriate saved model and evaluate. The output reads like

```
Test Accuracy is 0.4344
```

### Experiments on ImageNet-LT

___

Download the dataset [ImageNet2014]. Accordingly change the `data_root` in `ACVM-main/ImageNet-LT/main.py`.

```
cd ACVM-main/ImageNet-LT
```

To train a ResNet10 on ImageNet-LT using our ACVM,

```
python main.py --cfg ./config/ImageNet_LT/feat_uniform_with_CDBloss.yaml  --k_size 3 --alpha 0.5
```

In the config file, you can change the value of tau for our loss function.
To evaluate the final model on the test set,

```
python main.py --test --model_dir ./logs/ImageNet_LT/models/resnet10_uniform_cdbce
```

### Citations

____

[//]: # (These are reference links used in the body of this note and get stripped out when the markdown processor does its job. There is no need to format nicely because it shouldn't be seen.)


[CIFAR-10]: <hhttps://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz>
[CIFAR-100]: <https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz>
[ImageNet2014]: <https://image-net.org/index>