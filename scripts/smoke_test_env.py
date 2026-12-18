"""Phase 2 smoke test: verify all library imports and CPU execution inside .venv."""

import importlib
import sys

import numpy as np


def main() -> None:
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version.split()[0]}")
    print(f"Venv isolated (prefix != base_prefix): {sys.prefix != sys.base_prefix}")
    leaked_global = [p for p in sys.path if "Programs\\Python\\Python313\\Lib\\site-packages" in p]
    if leaked_global:
        raise RuntimeError(f"Global site-packages leaked into .venv sys.path: {leaked_global}")

    modules = [
        "tensorflow",
        "keras",
        "cv2",
        "shap",
        "streamlit",
        "numpy",
        "pandas",
        "sklearn",
        "matplotlib",
        "seaborn",
        "PIL",
        "yaml",
    ]
    print("\n=== IMPORT & VERSION CHECK ===")
    for name in modules:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "unknown")
        print(f"  {name}: {ver}")

    import cv2
    import shap
    import tensorflow as tf

    print("\n=== TENSORFLOW CPU SMOKE TEST ===")
    print("Physical devices:", tf.config.list_physical_devices())
    tf.keras.utils.set_random_seed(42)

    inputs = tf.keras.Input(shape=(64, 64, 3))
    x = tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(5, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    x_dummy = np.random.rand(12, 64, 64, 3).astype(np.float32)
    y_dummy = np.random.randint(0, 5, size=(12,), dtype=np.int32)
    hist = model.fit(x_dummy, y_dummy, epochs=2, batch_size=4, verbose=0)
    preds = model.predict(x_dummy[:2], verbose=0)
    print(f"Train loss (2 epochs): {[round(float(v), 4) for v in hist.history['loss']]}")
    print(f"Predict output shape: {preds.shape}, row sums: {np.round(preds.sum(axis=1), 5).tolist()}")

    print("\n=== OPENCV & FFT SMOKE TEST ===")
    blurred = cv2.GaussianBlur(x_dummy[0], (0, 0), sigmaX=1.5)
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(x_dummy[0, :, :, 0])))
    print(f"GaussianBlur shape: {blurred.shape}, FFT shape: {fft_mag.shape}")

    print("\n=== SHAP IMAGE MASKER SMOKE TEST ===")
    masker = shap.maskers.Image("inpaint_telea", (64, 64, 3))
    explainer = shap.Explainer(lambda imgs: model.predict(imgs, verbose=0), masker)
    shap_vals = explainer(x_dummy[:1], max_evals=20, batch_size=10)
    print(f"SHAP values shape: {shap_vals.values.shape}")
    print("\nALL PHASE 2 SMOKE TESTS PASSED.")


if __name__ == "__main__":
    main()
