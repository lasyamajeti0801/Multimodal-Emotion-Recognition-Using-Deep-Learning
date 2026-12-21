"""TensorFlow/Keras CNN baseline for Facial Emotion Recognition framework comparison."""

from __future__ import annotations

from ml.common.taxonomy import NUM_CLASSES


def build_tf_facial_cnn(input_shape: tuple[int, int, int] = (48, 48, 1), num_classes: int = NUM_CLASSES):
    """Build a compact Keras CNN matching the 48x48 input contract for benchmarking."""
    import tensorflow as tf

    inputs = tf.keras.Input(shape=input_shape, name="face_gray")
    x = tf.keras.layers.Conv2D(32, 3, padding="same", use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="embedding_128")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="emotion_probs")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="tf_facial_cnn_baseline")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
