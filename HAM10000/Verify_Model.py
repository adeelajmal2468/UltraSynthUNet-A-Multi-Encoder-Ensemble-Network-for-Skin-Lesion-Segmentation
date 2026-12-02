import tensorflow as tf
import numpy as np

model_path = (
    r"E:\HAM10000_seg\Weights\UltraSynthUNet_Joint"
    r"\HAM10000_UltraSynthUNetJoint_SavedModel"
)

model = tf.keras.models.load_model(
    model_path,
    compile=False
)

print("Model loaded successfully.")
print("Model name:", model.name)
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Total parameters:", model.count_params())

# Test a forward pass
dummy_input = np.random.rand(
    1, 224, 224, 3
).astype(np.float32)

prediction = model.predict(dummy_input, verbose=0)

print("Prediction shape:", prediction.shape)
print("Minimum probability:", prediction.min())
print("Maximum probability:", prediction.max())

assert np.isfinite(prediction).all()
assert prediction.shape == (1, 224, 224, 1)

print("Model inference successful.")