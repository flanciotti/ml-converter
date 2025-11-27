import joblib
import argparse
import os
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import coremltools as ct

def convert_joblib_to_coreml(joblib_path, mlmodel_path):
    # 1. Load the scikit-learn model
    model = joblib.load(joblib_path)
    print(f"✅ Model loaded from {joblib_path}")

    # 2. Convert to ONNX (temporary file)
    n_features = getattr(model, "n_features_in_", 1)
    initial_type = [('input', FloatTensorType([None, n_features]))]

    onnx_model = convert_sklearn(model, initial_types=initial_type)
    onnx_path = mlmodel_path + ".tmp.onnx"

    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"✅ Temporary ONNX model created at {onnx_path}")

    # 3. Convert ONNX → Core ML
    mlmodel = ct.converters.onnx.convert(model=onnx_path)
    mlmodel.save(mlmodel_path)
    print(f"✅ Core ML model saved to {mlmodel_path}")

    # 4. Delete temporary ONNX file
    if os.path.exists(onnx_path):
        os.remove(onnx_path)
        print(f"🗑️ Temporary ONNX file deleted: {onnx_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert scikit-learn joblib model to Core ML (.mlmodel)")
    parser.add_argument("-i", "--input", default="trained_model.joblib", help="Path to the input joblib model")
    parser.add_argument("-o", "--output", default="TrainedModel.mlmodel", help="Path to the output Core ML model")

    args = parser.parse_args()

    convert_joblib_to_coreml(args.input, args.output)
