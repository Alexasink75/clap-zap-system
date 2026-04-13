import tensorflow as tf
from load_audio_dataset import load_dataset

X, y = load_dataset("dataset_audio")

X = X[..., tf.newaxis]

model = tf.keras.Sequential([

    tf.keras.layers.Conv2D(32,(3,3),activation="relu",input_shape=X.shape[1:]),
    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Conv2D(64,(3,3),activation="relu"),
    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(64,activation="relu"),

    tf.keras.layers.Dense(1,activation="sigmoid")

])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(X,y,epochs=10)

model.save("clap_audio_model.h5")