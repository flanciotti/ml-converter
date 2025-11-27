# Scikit-learn → ONNX → Core ML Converter

This repository contains a Python script to convert a **scikit-learn** model saved in `.joblib` format into **Core ML (.mlmodel)** format.  
The conversion uses ONNX as a temporary intermediate step, which is automatically deleted after the process completes.

## 🚀 Requirements

It is strongly recommended to use a **virtual environment** to install dependencies safely, especially on macOS with Homebrew Python (PEP 668 compliant).

### Create and activate a virtual environment

Create a virtual environment in a folder called venv

```bash
python3 -m venv venv
```

#### Activate the virtual environment

```bash
source venv/bin/activate
```

## Install dependencies with

```bash
pip install -r requirements.txt
```

To deactivate the virtual environment when finished:

```bash
deactivate
```

## 🐍 Usage

Copy your trained_model.joblib into the project root.
Run the script:

```bash
python convert_to_coreml.py
```

### Command-line options

You can specify custom input and output paths using flags:

- input or -i → path to the input .joblib model (default: trained_model.joblib)
- output or -o → path to the output .mlmodel file (default: TrainedModel.mlmodel)
Example:

```bash
python convert_to_coreml.py -i my_model.joblib -o MyModel.mlmodel
```

## 📂 Output

trained_model.onnx → intermediate ONNX model
TrainedModel.mlmodel → final Core ML model, ready to import into Xcode

## ✅ Result

Your scikit-learn model is successfully converted and can be used in iOS/macOS projects via Core ML.
