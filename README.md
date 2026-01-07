# CNN Attention TP for UCBL DISS ImageMachineLearning Class

CNN Attention described by the paper: [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507).  

## Files
- [cnn_attention.py](cnn_attention.py) — 3 CNN implemenetations for image classification: CNN_Base, CNN_SE, CNN_Attn
- [inspect_data.py](inspect_data.py) — Inspect/visualize FashionMNIST dataset.

## Overview
CNN experiments on FashionMNIST comparing a baseline CNN, a Squeeze-and-Excitation variant, and an attention-augmented variant.
- CNN_Base: Two conv layers (32 channels), ReLU, max-pooling, and a final Linear classifier, identical for following variants 
- CNN_SE: Applies SEBlock (Squeeze-and-Excitation block using global average pooling and two Linear layers with sigmoid gate) after each conv to perform channel attention
- CNN_Attn: Applies nn.MultiheadAttention after each conv to perform channel attention

## Results after 15 epochs:
- CNN_Base: 91.39%
- CNN_SE: 90.12%
- CNN_Attn: 90.41%
On small datasets, the improvement of SE is smaller than on large datasets such as ImageNet (see paper). Attention mechanisms are more effective on large-scale data and higher-level latent representations (long-range dependencies that local convolutions cannot see).