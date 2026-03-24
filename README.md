# Femoral Artery Segmentation and Multi-Task Classification

This repository provides a modular and extensible framework for segmenting the femoral artery and performing multi-label pathology classification (7 heads).

## 🚀 Key Features

- **Multi-Task Learning**: Simultaneous segmentation and classification.
- **Loguru Integration**: High-fidelity, structured logging with automatic file rotation.
- **5-Fold Cross-Validation**: Built-in support for robust evaluation across all data splits.
- **Focal Loss & Class Weights**: Optimized for imbalanced medical datasets.
- **Multiple Architectures**: Support for U-Net (Baseline), Attention U-Net, ResUNet++, TransUNet, SegFormer-B2, and VMamba.
- **Modular Architecture**: Separate components for data loading, loss functions, and models.

## 📁 Project Structure

```text
├── config/             # Experiment configuration files (YAML)
├── data/               # Project data (images and masks)
├── outputs/            # Training results (saved models, logs, metrics)
├── src/                # Core library code
│   ├── data/           # Dataset handlers and augmentations
│   ├── models/         # Model architectures (U-Net, etc.)
│   ├── losses/         # Custom loss functions (Dice, Focal, etc.)
│   └── utils/          # Core metrics and helper functions
├── tools/              # Post-training analysis scripts
│   └── aggregate_metrics.py
├── utils/              # Data preparation and visualization scripts
│   ├── convert_metadata.py
│   └── visualize_loader.py
├── train.py            # Main training entry point
└── requirements.txt    # Python dependencies
```

## 🛠️ Installation

1. **Create Virtual Environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # Or .venv\Scripts\activate on Windows
   ```
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🏗️ Modelos Disponibles

El framework soporta múltiples arquitecturas configurables desde los archivos `.yaml` en `config/`:

| Modelo | Configuración | Notas |
| :--- | :--- | :--- |
| **U-Net (Baseline)** | `config/unet.yaml` | Arquitectura estándar, resolución 512x512. |
| **Attention U-Net** | `config/attention_unet.yaml` | Incluye Attention Gates en el decoder. |
| **ResUNet++** | `config/res_unet_plus_plus.yaml` | Usa bloques residuales, SE-blocks y ASPP. |
| **TransUNet** | `config/transunet.yaml` | **Híbrido (CNN + Transformer)**. Resolución **224x224**. |
| **SegFormer-B2** | `config/segformer.yaml` | **Transformer + MLP Decoder**. Resolución **512x512**. |
| **VMamba** | `config/vmamba.yaml` | **SSM (State Space Model)**. Resolución **224x224**. |

> [!IMPORTANT]
> **Nota sobre Architecturas Avanzadas (TransUNet y VMamba)**: Para estos modelos se utiliza por defecto una resolución de **224x224** (alineada con su esquema original y con ImageNet). Entrenar Transformers o arquitecturas SSM robustas desde cero es extremadamente costoso computacionalmente y requiere datasets masivos; el **fine-tuning** de pesos pre-entrenados permite obtener resultados superiores en menos tiempo.
> - **TransUNet**: Utiliza pesos automáticos de ResNet Encoder y ViT-Base Blocks (`timm`).
> - **VMamba**: Requiere descargar el archivo de pesos SOTA oficial y especificar su ubicacion en `config/vmamba.yaml` (`pretrained_path`).

## 📈 Usage

### 1. Training
To start training for a specific fold (0-4) using the baseline U-Net model:
```bash
python train.py --config config/unet.yaml --fold 0
```

#### Multi-GPU & GPU Selection
You can specify which GPUs to use directly from the command line. This overrides the configuration file:
- **Single GPU**: `python train.py --fold 0 --gpu 0`
- **Multi-GPU**: `python train.py --fold 0 --gpu 0,1` (Uses `DataParallel` automatically)

python train.py --config config/transunet.yaml --fold 0
```

Logs y modelos se guardarán en la carpeta correspondiente en `outputs/`.

### 2. Massive Fold Training and Evaluation
To execute **all models** (all `.yaml` files in the `config/` folder) across all **5 folds** on a specific GPU (e.g. for a Linux server), use the included bash script. It automatically triggers `tools/aggregate_metrics.py` for each model after completing its folds.
```bash
chmod +x run_all_experiments.sh
./run_all_experiments.sh
```
The script defaults to **GPU 1** and automatically skips `test_run.yaml`.

### 3. Sequential Fold Training
To run multiple folds in sequence (e.g., if you have one GPU and want to leave it training overnight):
```bash
python tools/train_folds.py --folds 2 3 4 --gpu 1 --config config/unet.yaml
```

### 4. Aggregating Results
Once all 5 folds are complete, calculate the average metrics:
```bash
python tools/aggregate_metrics.py --exp femoral_simple_baseline
```

### 3. Data Visualization
Verify the dataloader and augmentations:
```bash
python utils/visualize_loader.py
```

## 📊 Metrics
The framework tracks **Dice Coefficient**, **IoU**, and per-class **Accuracy, Precision, Recall, and F1-Score**. All metrics are saved to `best_metrics.json` in the experiment folder.

## 📝 Dataset Format
The project expects `metadata.json` and a `data/` directory. Each case folder should contain a `Front/` subfolder with `bones.png` (RGB) and `mask.png` (Binary).
