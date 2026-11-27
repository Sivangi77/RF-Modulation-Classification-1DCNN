# Automatic Modulation Classification Under Fading Channels Using 1D-CNNs

A lightweight 1D Convolutional Neural Network using depthwise separable convolutions for baseband In-phase/Quadrature (I/Q) modulation classification on the RadioML 2016.10a dataset across SNRs from -20 dB to +18 dB.

## Dataset & Pipeline Overview
- **Dataset:** RadioML 2016.10a (`(2, 128)` I/Q time-series windows across 11 modulation classes over SNRs from -20 dB to +18 dB)
- **Preprocessing:** Per-sample $\ell_2$-norm energy normalization followed by a stratified 80/20 train-test split
- **Architecture:** Initial `Conv1d` layer followed by depthwise separable 1D convolution blocks (`DepthwiseSeparable1DBlock`), pooling, dropout, and a linear classifier

## Results
- **Classification Accuracy at 0 dB SNR:** **79.10%**
- **Mean Classification Accuracy ($\ge 10\text{ dB}$ SNR):** **84.63%**
- **Overall Test Accuracy (-20 dB to +18 dB):** **57.17%**

![Classification Accuracy vs. SNR](amc_accuracy_vs_snr.png)

![Normalized Confusion Matrix at 0 dB SNR](amc_confusion_matrix_0db.png)
