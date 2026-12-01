"""
Convierte el clasificador de edad (Keras) a ONNX para ejecutarlo en el navegador.

Se ejecuta dentro de la imagen de age-detection (TensorFlow 2.17):

  docker run --rm -v "$PWD/age-detection/model:/m:ro" -v "$PWD/web:/web" \
      --entrypoint bash pixelar-menores-age-detection -c \
      "pip install -q numpy==1.26.4 onnx==1.16.2 onnxruntime==1.19.2 && \
       pip install -q --no-deps tf2onnx==1.16.1 && \
       python /web/tools/convert_age_model.py"

Genera web/models/age_classifier.onnx (fp32) y age_classifier.int8.onnx (cuantizado).
"""
import numpy as np
import tensorflow as tf
import tf2onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

SRC = '/m/age_classifier.keras'
OUT = '/web/models/age_classifier.onnx'
OUT_Q = '/web/models/age_classifier.int8.onnx'

trained = tf.keras.models.load_model(SRC, compile=False)


def to_float32(cfg):
    """El modelo se entrenó con mixed_float16; el runtime WASM del navegador
    necesita float32, así que se reconstruye la red en float32 con los mismos pesos."""
    if isinstance(cfg, dict):
        return {k: ('float32' if v == 'mixed_float16' else to_float32(v)) for k, v in cfg.items()}
    if isinstance(cfg, list):
        return [to_float32(v) for v in cfg]
    return cfg


model = tf.keras.Model.from_config(to_float32(trained.get_config()))
model.set_weights([w.astype(np.float32) for w in trained.get_weights()])


@tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32, name='image')])
def serve(image):
    return {'minor_prob': model(image, training=False)}


tf2onnx.convert.from_function(serve, input_signature=serve.input_signature,
                              opset=17, output_path=OUT)
quantize_dynamic(OUT, OUT_Q, weight_type=QuantType.QUInt8)

# Validación: mismas probabilidades que Keras con entradas realistas
rng = np.random.default_rng(0)
x = rng.uniform(0, 255, size=(8, 224, 224, 3)).astype(np.float32)
ref = trained(x, training=False).numpy().astype(np.float32).ravel()
print('keras fp32 vs original  max |diff| =',
      float(np.abs(model(x, training=False).numpy().ravel() - ref).max()))
for path in (OUT, OUT_Q):
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    got = sess.run(None, {sess.get_inputs()[0].name: x})[0].ravel()
    print(path, 'max |diff| =', float(np.abs(got - ref).max()))
