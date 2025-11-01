# FGSM & PGD Adversarial Playground

An interactive Streamlit application for exploring adversarial attacks on deep neural networks. This project demonstrates **Fast Gradient Sign Method (FGSM)** and **Projected Gradient Descent (PGD)** attacks on pretrained ImageNet models, complete with an overall explanation of the attacks and provides hands-on experimentation tools.

![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)
![PyTorch](https://img.shields.io/badge/pytorch-2.0+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)


## Quick Start

### Prerequisites
- Python 3.12 or higher
- pip package manager

### Installation & Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the application**
   ```bash
   streamlit run app.py
   ```

3. **Open your browser**
   Navigate to `http://localhost:8501` to start exploring!

## Usage Guide

### 🏠 **Home Page**
Start here to understand the theoretical foundations:
- Learn about FGSM and PGD attack mechanisms
- Study the mathematical formulations
- Compare attack characteristics and trade-offs
- Understand defense strategies

### 🎮 **Playground**
Put theory into practice:
1. **Choose a model** (ResNet18, MobileNetV2, or AlexNet)
2. **Upload an image** or use the provided sample
3. **Select attack type** (FGSM or PGD)
4. **Adjust parameters** (epsilon, PGD steps)
5. **Visualize results** with various analysis tools

## Playground Architecture

The project is modularized for clarity and maintainability:

```
adversarial-playground/
├── app.py              # Main Streamlit application with navigation
├── home.py             # Educational content and theory
├── playground.py       # Interactive attack playground
├── model_utils.py      # Model loading and prediction utilities
├── attacks.py          # FGSM and PGD attack implementations
├── utils.py            # General utility functions
├── visualize.py        # Visualization and plotting functions
├── requirements.txt    # Python dependencies
├── LICENSE             # MIT license
└── README.md
```

## Attack Methods

### **FGSM (Fast Gradient Sign Method)**
- **Type**: Single-step attack
- **Speed**: Very fast (one gradient computation)
- **Formula**: `x_adv = x + ε · sign(∇_x J(θ, x, y))`
- **Use case**: Quick evaluation and baseline attacks

### **PGD (Projected Gradient Descent)**
- **Type**: Multi-step iterative attack
- **Speed**: Slower but more powerful
- **Formula**: `x_{t+1} = Π_{x+S}(x_t + α · sign(∇_{x_t} J(θ, x_t, y)))`
- **Use case**: Robust evaluation and stronger adversarial examples

## Configuration

### **Attack Parameters**
- **Epsilon (ε)**: Controls perturbation magnitude (0.0 - 0.5)
- **PGD Steps**: Number of iterative refinements (1 - 40)
- **Model Choice**: ResNet18, MobileNetV2, or AlexNet

### **Visualization Options**
- **Difference Scale**: Amplifies perturbation visibility (1.0 - 40.0)
- **Top-K Predictions**: Number of predictions to display (1 - 10)
- **Saliency Maps**: Gradient-based attention visualization
- **Pixel Histograms**: Statistical comparison of image distributions


## Future Enhancements

- **Additional attack methods** (C&W, DeepFool, etc.)
- **Defense mechanisms** (adversarial training, input preprocessing)
- **Batch processing** for multiple images
- **Export functionality** for results and visualizations
- **Model comparison** across different architectures
- **Custom model support** for user-trained models

## Team

This project was developed by:

- **Anass Anhari**
- **Eric Gitonga**
- **Pol Vidal**

*Cybersecurity in ML - 2025*

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.