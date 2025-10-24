from keras.models import Sequential
from keras.layers import Input, Conv1D, MaxPooling1D, Flatten, Dense
from keras.initializers import RandomNormal
from keras.regularizers import l2
from keras.callbacks import EarlyStopping
from config import SEQ_LENGTH, EPOCHS, BATCH_SIZE

def build_model(seq_length=SEQ_LENGTH):
    model = Sequential([
        Input(shape=(seq_length, 4), name='input_layer'),
        Conv1D(32, kernel_size=8, activation='relu',
               kernel_initializer=RandomNormal(mean=0., stddev=0.05),
               kernel_regularizer=l2(1e-2), name='conv1d_layer'),
        MaxPooling1D(pool_size=2, name='maxpool_layer'),
        Flatten(name='flatten_layer'),
        Dense(1, activation='sigmoid', name='output_layer')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def get_callbacks():
    return [EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]

def train_model(model, X_train, y_train, X_val=None, y_val=None):
    val = (X_val, y_val) if X_val is not None else None
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_data=val, callbacks=get_callbacks(), verbose=1
    )
    return history

def verify_model_weights(model):
    for i, layer in enumerate(model.layers):
        print(f"Layer {i} ({layer.name}): {len(layer.get_weights())} weight arrays")

__all__ = ['build_model', 'train_model', 'get_callbacks', 'verify_model_weights']
