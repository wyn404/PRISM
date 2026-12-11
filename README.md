# PRISM: Towards Efficient and Powerful Multivariate Time Series Modeling via Frequency-Aware Partial Mixing

*by: Yining Wang, Fujun Han, Ke Li, Shicheng Dai, Longfei Yu, and Zhaohui Peng*

### 🎉 This paper has been accepted for publication at AAAI 2027, with an overall acceptance rate of ~13.2% 🎉

![Python](https://img.shields.io/badge/python-3.8-brightgreen.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-orange.svg)

## Abstract

Multivariate Time Series (MTS) analysis is fundamental to a wide range of applications, \textit{e.g.}, human health monitoring and industrial time series forecasting.
Most existing methods mainly focus on Transformer- and GNN-based architectures, yet they still ignore two key limitations, \textit{i.e.}, high computational costs and limited adaptability across diverse tasks.
To address these issues, we propose \textbf{PRISM}, a partial-mixing and frequency-aware spectral modeling framework for MTS analysis.
Specifically, PRISM incorporates a Bottleneck Adaptive Spectral Block (BASB) that leverages Fourier analysis to selectively refine low-frequency components while processing high-frequency components in a lightweight manner, enabling effective modeling of both long-range and short-range temporal dependencies with improved efficiency.
Then, an Asymmetric Partial-Mixing Block (APMB) is introduced to capture local patterns and facilitate cross-channel information fusion through depthwise separable convolutions and channel shuffle operations with minimal computational overhead.
Finally, comprehensive experiments on classification and forecasting benchmarks demonstrate that PRISM consistently outperforms competitive works, \textit{e.g.}, achieving gains of 1.80\% on ISRUC-S3 and 1.25\% on UCI-HAR.
At the same time, PRISM maintains low computational complexity, requiring substantially fewer FLOPs and enabling faster inference.
The code is available at https://github.com/wyn404/PRISM.

<img src="./misc/model.png" alt="PRISM Architecture" style="width: 95%;" />

## Datasets

### Forecasting

Forecasting datasets are available at [TimesNet](https://github.com/thuml/Time-Series-Library).

### Classification

- UCR and UEA classification datasets are available at https://www.timeseriesclassification.com.
- UCI-HAR and Sleep-EDF datasets are provided by [TS-TCC](https://github.com/emadeldeen24/TS-TCC).
- ISRUC-S3 dataset is provided by [FC-STGNN](https://github.com/Frank-Wang-oss/FCSTGNN).

## Citation

If you find this code useful for your research, please cite our paper [PRISM: Towards Efficient and Powerful Multivariate Time Series Modeling via Frequency-Aware Partial Mixing](https://arxiv.org/pdf/2612.10454).


```bibtex
@article{wang2026prism,
  title={PRISM: Towards Efficient and Powerful Multivariate Time Series Modeling via Frequency-Aware Partial Mixing},
  author={Wang, Yining and Han, Fujun and Li, Ke and Dai, Shicheng and Yu, Longfei and Peng, Zhaohui},
  journal={arXiv preprint arXiv:2612.10454},
  year={2026}
}
```

## Acknowledgements

Our work builds upon and is inspired by the following works:

- [TSLANet](https://github.com/emadeldeen24/TSLANet/)
- [TimesNet](https://github.com/thuml/Time-Series-Library)
- [TS-TCC](https://github.com/emadeldeen24/TS-TCC)
- [FC-STGNN](https://github.com/Frank-Wang-oss/FCSTGNN)
