# Models and their sources

None of the models is a new architecture. Each is a standard model family, written in PyTorch or taken from scikit-learn, and adapted to windows of CSI amplitudes. This page gives the source each one builds on and describes what the code in `src/` does. It was written from the code, so where it and the submitted report differ, this page describes the code.

## Input

Each packet gives 90 amplitude values: 3 receive antennas × 30 subcarrier groups for one transmit stream, as reported by the Intel 5300 CSI tool [1]. Features are ordered antenna by antenna (features 0–29 are antenna 1's subcarriers). Phase is not used by default; the Figshare prepare step can add phase differences (`--features`). Features are min-max scaled with statistics from the training split only.

A window is 10 consecutive packets (`--window-size`) from one recording at one reference point. The models output a probability for each reference point. The predicted location is the coordinate of the most probable reference point (`--aggregation argmax`), or a probability-weighted average of reference-point coordinates (`weighted`).

## Classical baselines (`classical_csi_baselines_windowed.py`)

| Model | Setting in the code | Source |
| --- | --- | --- |
| k-NN | standardised features, k = 5, distance-weighted | fingerprint matching as in RADAR [2] |
| SVM | standardised features, RBF kernel, C = 10, gamma `scale`; probabilities by Platt scaling, combined over pairs of classes | [3], [4], [24] |
| Random Forest | 500 trees | [5] |

The classical models are trained on single packets. At test time their per-packet probabilities are averaged over each window, so they produce one estimate per window, like the neural models.

`deepfi_pipeline.py baselines` runs the same three kinds of model per packet, without windows. Its Random Forest has 300 trees by default.

## DeepFi-style autoencoders (`deepfi_pipeline.py`)

Based on the idea of DeepFi [6]: one network per reference point, used as that point's fingerprint.

- One denoising autoencoder per reference point: 90 → 500 → 300 → 150 → 50 and back to 90, sigmoid activations, trained with mean-squared reconstruction error and Gaussian input noise (σ = 0.01) using Adam.
- A test packet's score for a reference point is exp(−e / (λσ)), where e is its reconstruction error under that point's autoencoder and σ is the standard deviation of the window's errors over all reference points. Scores are averaged over the window and normalised across reference points.

This is a simplified DeepFi, not a reproduction. The matching rule is DeepFi's: a likelihood from the reconstruction error, averaged over packets. Two things differ:

- Training. DeepFi pre-trains each network as stacked restricted Boltzmann machines, unrolls it and fine-tunes it with backpropagation. This version starts from random weights and trains with Adam and input noise.
- The scale σ. DeepFi defines it from the variance of the input data. This version uses the standard deviation of the window's errors over all reference points.

The submitted version computed σ separately for each reference point, from that point's own errors. That cancelled the size of the error, so a point that reconstructed a window badly could outscore one that reconstructed it well. DeepFi-style figures in the submitted report used that rule.

## CNN (`cnn_csi_windowed.py`)

A small convolutional network [7] applied to each window as a single-channel image of packets × features:

- 5 convolution layers, each followed by batch normalisation [8] and ReLU: 3 × 5, 3 × 3, max-pool over features (1 × 2), 3 × 3, 3 × 3, max-pool over both axes (2 × 2), 3 × 3. Channels 32, 32, 64, 64, 128.
- Global average pooling, then a two-layer classifier with dropout 0.2.

Because the kernels span 3 packets as well as neighbouring features, the CNN also combines information across time.

## TCN (`tcn_csi_windowed.py`)

Follows the generic temporal convolutional network of Bai, Kolter and Koltun [9], with dilated causal convolutions as in WaveNet [10] and residual connections [11]:

- Each packet is projected from 90 to 64 values (linear layer and ReLU).
- 4 residual blocks with dilations 1, 2, 4 and 8. Each block has two causal 1-D convolutions (kernel 3), each followed by batch normalisation, ReLU and dropout 0.2. A 1 × 1 convolution matches channels on the residual path where needed.
- Global average pooling over time, then a two-layer classifier.

Differences from [9]: batch normalisation replaces weight normalisation, ordinary dropout replaces dropout of whole channels, and the input projection and pooling head are added for classification.

The receptive field is 1 + 2 × (3 − 1) × (1 + 2 + 4 + 8) = 61 packets, longer than the 10-packet window. The convolutions are causal, so each output sees only its own packet and the earlier ones. Only the last output sees the whole window, and the average over outputs counts early packets more often than late ones.

## Transformer, original (`transformer_csi_windowed.py`)

A Transformer encoder [12] over the packets of a window:

- Each packet is projected linearly from 90 values to 128.
- A learned classification token is prepended, as in BERT [13] and ViT [14], and learned position embeddings are added.
- 3 encoder layers with layer normalisation before each sub-layer (pre-norm, analysed in [15]), 4 attention heads, feed-forward size 256, GELU [16], dropout 0.1.
- The classification token's output is normalised and passed to a two-layer classifier.

## Transformer, tuned (`transformer_csi_tuned.py`)

The same design with these changes:

- The input projection is LayerNorm → Linear → GELU → dropout (`--input-dropout`).
- The first LayerNorm works on each packet across its 90 features. It removes the packet's average level and scale, so the model sees only the pattern over antennas and subcarriers. The CNN, the TCN and the original Transformer have no such step.
- Layer normalisation after each sub-layer by default (`--norm-first` restores pre-norm).
- Pooling by the classification token or by averaging over packets (`--pooling`).
- Training uses label smoothing [17], AdamW [18], a cosine learning-rate schedule [19], gradient clipping and early stopping on validation accuracy.

The final configuration in the report ("Focus C") is `d_model` 128, 4 heads, 2 layers, feed-forward 384, dropout 0.2, input dropout 0.05, label smoothing 0.02, learning rate 5 × 10⁻⁴ and weight decay 10⁻⁴.

## Shared training (CNN, TCN, original Transformer)

Cross-entropy, AdamW [18] (learning rate 10⁻³, weight decay 10⁻⁴), cosine schedule [19], 30 epochs. The checkpoint with the best validation accuracy is kept; see [model selection and validation](EXPERIMENTS.md#model-selection-and-validation).

## Direction adaptation (`direction_adaptation.py`)

The methods compared in the direction-adaptation experiment ([instructions](EXPERIMENTS.md#14-direction-adaptation-experiment)):

| Method | What it uses from the target direction | Source |
| --- | --- | --- |
| `source_only` | nothing | – |
| `standardise` | unlabelled pool: per-feature mean and standard deviation | – |
| `coral` | unlabelled pool: feature covariance | CORAL [20] |
| `adabn` | unlabelled pool: BatchNorm statistics (CNN and TCN only) | AdaBN [21] |
| `dann` | unlabelled pool, through a domain classifier behind gradient reversal | DANN [22] |
| `fewshot_k<k>` | k labelled windows per class, the earliest in each recording | fine-tuning |
| `oracle` | the whole labelled pool; an upper reference, not an adaptation method | – |

## Angle estimation (`angle_estimation.py`)

Classical beam scanning rather than a trained model ([instructions](EXPERIMENTS.md#15-transmitter-angle-estimation)). For each window the 3 × 3 correlation between antennas is averaged over packets and subcarriers, and the estimate is the angle whose expected antenna phases match it best. Before that, a constant phase per antenna, measured at the calibration direction, is removed.

SpotFi [23] also estimates angles with three-antenna Intel 5300 receivers, but it separates reflections by estimating angle and time of flight together. This script does not, so strong reflections will bias its estimates.

## References

1. D. Halperin, W. Hu, A. Sheth and D. Wetherall, "Tool release: gathering 802.11n traces with channel state information," *ACM SIGCOMM Computer Communication Review*, 41(1), 2011.
2. P. Bahl and V. N. Padmanabhan, "RADAR: an in-building RF-based user location and tracking system," *IEEE INFOCOM*, 2000.
3. C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, 20(3), 1995.
4. J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, MIT Press, 2000.
5. L. Breiman, "Random forests," *Machine Learning*, 45(1), 2001.
6. X. Wang, L. Gao, S. Mao and S. Pandey, "DeepFi: deep learning for indoor fingerprinting using channel state information," *IEEE WCNC*, 2015; extended in "CSI-based fingerprinting for indoor localization: a deep learning approach," *IEEE Transactions on Vehicular Technology*, 66(1), 2017.
7. Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, 86(11), 1998.
8. S. Ioffe and C. Szegedy, "Batch normalization: accelerating deep network training by reducing internal covariate shift," *ICML*, 2015.
9. S. Bai, J. Z. Kolter and V. Koltun, "An empirical evaluation of generic convolutional and recurrent networks for sequence modeling," arXiv:1803.01271, 2018.
10. A. van den Oord et al., "WaveNet: a generative model for raw audio," arXiv:1609.03499, 2016.
11. K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," *CVPR*, 2016.
12. A. Vaswani et al., "Attention is all you need," *NeurIPS*, 2017.
13. J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: pre-training of deep bidirectional transformers for language understanding," *NAACL*, 2019.
14. A. Dosovitskiy et al., "An image is worth 16x16 words: transformers for image recognition at scale," *ICLR*, 2021.
15. R. Xiong et al., "On layer normalization in the transformer architecture," *ICML*, 2020.
16. D. Hendrycks and K. Gimpel, "Gaussian error linear units (GELUs)," arXiv:1606.08415, 2016.
17. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens and Z. Wojna, "Rethinking the inception architecture for computer vision," *CVPR*, 2016.
18. I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," *ICLR*, 2019.
19. I. Loshchilov and F. Hutter, "SGDR: stochastic gradient descent with warm restarts," *ICLR*, 2017.
20. B. Sun, J. Feng and K. Saenko, "Return of frustratingly easy domain adaptation," *AAAI*, 2016.
21. Y. Li, N. Wang, J. Shi, X. Hou and J. Liu, "Adaptive batch normalization for practical domain adaptation," *Pattern Recognition*, 80, 2018.
22. Y. Ganin et al., "Domain-adversarial training of neural networks," *Journal of Machine Learning Research*, 17(59), 2016.
23. M. Kotaru, K. Joshi, D. Bharadia and S. Katti, "SpotFi: decimeter level localization using WiFi," *ACM SIGCOMM*, 2015.
24. T.-F. Wu, C.-J. Lin and R. C. Weng, "Probability estimates for multi-class classification by pairwise coupling," *Journal of Machine Learning Research*, 5, 2004.
