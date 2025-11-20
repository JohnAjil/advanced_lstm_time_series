import tensorflow as tf
from tensorflow.keras import layers, models

def build_lstm(input_shape, units=64, n_layers=1, dropout=0.2, bidirectional=False):
    inputs = tf.keras.Input(shape=input_shape)
    x = inputs
    for i in range(n_layers):
        return_sequences = (i < n_layers-1)
        if bidirectional:
            x = layers.Bidirectional(layers.LSTM(units, return_sequences=return_sequences))(x)
        else:
            x = layers.LSTM(units, return_sequences=return_sequences)(x)
        x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1)(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
