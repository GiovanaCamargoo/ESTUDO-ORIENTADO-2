# Versão inicial do pipeline (teste do ambiente, 1 época). NÃO gera os resultados do relatório:
# o pipeline usado nos experimentos é ../pipeline_data_augmentation.ipynb.
# Atenção: o passo de pré-processamento abaixo divide por 65535 antes do preprocess_input, mas o Keras
# já entrega os pixels em 0-255; por isso a acurácia obtida (0,6258) coincide com a proporção da classe 0
# no teste (1040/1662). O notebook dos experimentos não faz essa divisão.
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


# Caminhos no meu PC (Pode trocar para o de vocês)

train_dir = r'C:\Users\Amanda\Desktop\patches\train'
val_dir = r'C:\Users\Amanda\Desktop\patches\val'
test_dir = r'C:\Users\Amanda\Desktop\patches\test'

# Classes (Deixei 0 e 1: 0 é tecido normal e 1 é detectado microcalcificação)
classes = ['0', '1']
n_classes = len(classes)


# PARÂMETROS
batch_size = 32 # Sugestão 
IMG_SHAPE = 256 # As imagens vieram do INBreast
epochs = 1 # Sugestão


# Leitura das pastas conforme download do banco
# color_mode='rgb' converte escala de cinza para 3 canais automaticamente
# As imagens estao em escala de cinza, 16b e 256*256.
print("Treino:")
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    labels='inferred',
    label_mode='int',
    class_names=classes,
    color_mode='rgb',
    image_size=(IMG_SHAPE, IMG_SHAPE),
    batch_size=batch_size,
    shuffle=True,
    seed=42,
)

print("Validação:")
val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    labels='inferred',
    label_mode='int',
    class_names=classes,
    color_mode='rgb',
    image_size=(IMG_SHAPE, IMG_SHAPE),
    batch_size=batch_size,
    shuffle=False,
)

print("Teste:")
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    labels='inferred',
    label_mode='int',
    class_names=classes,
    color_mode='rgb',
    image_size=(IMG_SHAPE, IMG_SHAPE),
    batch_size=batch_size,
    shuffle=False,
)

# PRÉ-PROCESSAMENTO (16 BITS -> RESNET50)
# Adapta a resolução para ser aceita na RESNET
def preprocess_16bit_for_resnet(x, y):
  x = tf.cast(x, tf.float32)
  # Converte de faixa 16-bit (0..65535) para faixa compatível com 0..255
  x = (x / 65535.0) * 255.0
  # Aplica o pré-processamento padrão da ResNet50 (BGR + centralização)
  x = preprocess_input(x)
  return x, y


train_data_gen = train_ds.map(
    preprocess_16bit_for_resnet, num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

val_data_gen = val_ds.map(
    preprocess_16bit_for_resnet, num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

test_data_gen = test_ds.map(
    preprocess_16bit_for_resnet, num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

# MODELO BASE RESNET50 (Codigo antigo que usei para classificar imagem histologica)
base_model = ResNet50(
    input_shape=(IMG_SHAPE, IMG_SHAPE, 3),
    include_top=False,
    weights='imagenet',
)

# Congela o modelo base na etapa inicial (mantem apenas camada de convolucao)
base_model.trainable = False

# Topo customizado (em geral para reduzir o overfitting)
inputs = tf.keras.Input(shape=(IMG_SHAPE, IMG_SHAPE, 3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(n_classes, activation='softmax')(x)

model_resnet = Model(inputs=inputs, outputs=predictions)

# Compilação (sem class_weight, por enquanto, pq vai ter data augmentation)
model_resnet.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'],
)

model_resnet.summary()


# TREINAMENTO
history_resnet = model_resnet.fit(
    train_data_gen,
    epochs=epochs,
    validation_data=val_data_gen,
)

# Avaliação final no conjunto de teste (apenas para teste incial se tudo funcionou)
test_loss, test_acc = model_resnet.evaluate(test_data_gen)
print(f'Acurácia no teste: {test_acc:.4f}')