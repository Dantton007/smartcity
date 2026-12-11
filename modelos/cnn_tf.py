def construir(classes,tamanho=64,mlp=False):
    import tensorflow as tf
    L=tf.keras.layers
    entradas=L.Input((tamanho,tamanho,3))
    if mlp:
        x=L.Flatten()(entradas); x=L.Dense(64,activation='relu')(x)
    else:
        x=L.Conv2D(16,3,padding='same',activation='relu',name='conv1')(entradas)
        x=L.MaxPooling2D()(x)
        x=L.Conv2D(32,3,padding='same',activation='relu',name='conv2')(x)
        x=L.MaxPooling2D()(x); x=L.GlobalAveragePooling2D()(x)
        x=L.Dense(64,activation='relu')(x)
    x=L.Dropout(.25)(x)
    modelo=tf.keras.Model(entradas,L.Dense(classes)(x))
    modelo.compile(optimizer=tf.keras.optimizers.Adam(.001),loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),metrics=['accuracy'])
    return modelo
