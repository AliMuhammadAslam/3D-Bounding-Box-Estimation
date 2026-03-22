# Training script for 3D bounding box estimation (KITTI dataset).
# Trains a VGG-style CNN to predict object dimensions and orientation
# from 2D image patches.
#
# Outputs: weights.hdf5, dims_avg.json, logs/

import os
import copy
import json

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.layers import (
    Flatten, Dense, Dropout, Reshape, Lambda,
    Conv2D, MaxPooling2D, LeakyReLU, Input,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ModelCheckpoint

# config
BIN          = 2      # number of orientation bins
OVERLAP      = 0.1    # bin overlap fraction
NORM_H       = 224
NORM_W       = 224
BATCH_SIZE   = 8      # lower to 4 if CPU runs out of memory
VEHICLES     = ['Car', 'Truck', 'Van', 'Tram']
LABEL_DIR    = 'training/label_2/'
IMAGE_DIR    = 'training/image_2/'
WEIGHTS_FILE = 'weights.hdf5'
DIMS_AVG_FILE = 'dims_avg.json'

# Full dataset = ~374 steps/epoch. Cap to 100 to keep each epoch ~5 min on CPU.
# The generator reshuffles each epoch so all data is eventually covered.
MAX_EPOCHS          = 5
EARLY_STOP_PATIENCE = 5
STEPS_PER_EPOCH_CAP = 100

# ImageNet BGR channel means (VGG-style normalisation)
IMAGENET_MEAN = np.array([[[103.939, 116.779, 123.68]]], dtype=np.float32)


def compute_anchors(angle):
    """Return list of (bin_index, offset) pairs for the given angle."""
    anchors = []
    wedge   = 2.0 * np.pi / BIN
    l_idx   = int(angle / wedge)
    r_idx   = l_idx + 1

    if (angle - l_idx * wedge) < wedge / 2.0 * (1 + OVERLAP / 2.0):
        anchors.append([l_idx, angle - l_idx * wedge])

    if (r_idx * wedge - angle) < wedge / 2.0 * (1 + OVERLAP / 2.0):
        anchors.append([r_idx % BIN, angle - r_idx * wedge])

    return anchors


def compute_angle(orientation, confidence):
    """Decode predicted orientation bins back to KITTI alpha (radians)."""
    max_anc = np.argmax(confidence)
    c, s    = orientation[max_anc]

    c            = float(np.clip(c, -1.0, 1.0))
    angle_offset = np.arccos(c) if s > 0 else -np.arccos(c)

    wedge        = 2.0 * np.pi / BIN
    angle_offset = (angle_offset + max_anc * wedge) % (2.0 * np.pi)

    # reverse the +pi/2 shift applied during preprocessing
    angle_offset -= np.pi / 2.0
    if angle_offset > np.pi:
        angle_offset -= 2.0 * np.pi

    return angle_offset


def parse_annotation(label_dir, image_dir):
    """Parse KITTI labels and compute per-class mean dimensions."""
    all_objs = []
    dims_avg = {cls: np.zeros(3, dtype=float) for cls in VEHICLES}
    dims_cnt = {cls: 0 for cls in VEHICLES}

    for label_file in sorted(os.listdir(label_dir)):
        image_file = label_file.replace('txt', 'png')

        for raw in open(label_dir + label_file).readlines():
            fields    = raw.strip().split()
            if len(fields) < 15:
                continue
            truncated = abs(float(fields[1]))
            occluded  = abs(float(fields[2]))

            if fields[0] in VEHICLES and truncated < 0.1 and occluded < 0.1:
                # shift alpha by +pi/2 to avoid discontinuity at +-pi
                new_alpha = float(fields[3]) + np.pi / 2.0
                if new_alpha < 0:
                    new_alpha += 2.0 * np.pi
                new_alpha = new_alpha % (2.0 * np.pi)

                obj = {
                    'name'     : fields[0],
                    'image'    : image_file,
                    'xmin'     : int(float(fields[4])),
                    'ymin'     : int(float(fields[5])),
                    'xmax'     : int(float(fields[6])),
                    'ymax'     : int(float(fields[7])),
                    'dims'     : np.array([float(x) for x in fields[8:11]]),
                    'new_alpha': new_alpha,
                }

                n = dims_cnt[obj['name']]
                dims_avg[obj['name']] = (n * dims_avg[obj['name']] + obj['dims']) / (n + 1)
                dims_cnt[obj['name']] += 1
                all_objs.append(obj)

    return all_objs, dims_avg


def encode_labels(all_objs, dims_avg):
    """Convert dims to residuals and encode orientation into bins (in-place)."""
    for obj in all_objs:
        obj['dims'] = obj['dims'] - dims_avg[obj['name']]

        def make_orient_conf(alpha):
            orientation = np.zeros((BIN, 2), dtype=np.float32)
            confidence  = np.zeros(BIN, dtype=np.float32)
            for anc_idx, offset in compute_anchors(alpha):
                orientation[anc_idx] = [np.cos(offset), np.sin(offset)]
                confidence[anc_idx]  = 1.0
            confidence /= confidence.sum()
            return orientation, confidence

        obj['orient'],         obj['conf']        = make_orient_conf(obj['new_alpha'])
        obj['orient_flipped'], obj['conf_flipped'] = make_orient_conf(
            (2.0 * np.pi - obj['new_alpha']) % (2.0 * np.pi)
        )


def prepare_input_and_output(inst, image_dir):
    """Load and preprocess one image patch; apply random horizontal flip."""
    xmin, ymin, xmax, ymax = inst['xmin'], inst['ymin'], inst['xmax'], inst['ymax']
    img = cv2.imread(image_dir + inst['image'])

    if img is None or xmin >= xmax or ymin >= ymax:
        dummy = np.zeros((NORM_H, NORM_W, 3), dtype=np.float32)
        return dummy, inst['dims'], inst['orient'], inst['conf']

    patch = copy.deepcopy(img[ymin:ymax + 1, xmin:xmax + 1]).astype(np.float32)

    flip = np.random.binomial(1, 0.5)
    if flip == 1:
        patch = cv2.flip(patch, 1)

    patch = cv2.resize(patch, (NORM_W, NORM_H))
    patch = patch - IMAGENET_MEAN

    if flip == 1:
        return patch, inst['dims'], inst['orient_flipped'], inst['conf_flipped']
    return patch, inst['dims'], inst['orient'], inst['conf']


def data_gen(all_objs, batch_size, image_dir):
    """Infinite shuffled batch generator."""
    n    = len(all_objs)
    keys = list(range(n))
    np.random.shuffle(keys)
    lo, hi = 0, min(batch_size, n)

    while True:
        if lo == hi:
            lo, hi = 0, min(batch_size, n)
            np.random.shuffle(keys)

        bsz     = hi - lo
        x_batch = np.zeros((bsz, NORM_H, NORM_W, 3), dtype=np.float32)
        d_batch = np.zeros((bsz, 3),      dtype=np.float32)
        o_batch = np.zeros((bsz, BIN, 2), dtype=np.float32)
        c_batch = np.zeros((bsz, BIN),    dtype=np.float32)

        for i, key in enumerate(keys[lo:hi]):
            img, dim, ori, con = prepare_input_and_output(all_objs[key], image_dir)
            x_batch[i] = img
            d_batch[i] = dim
            o_batch[i] = ori
            c_batch[i] = con

        yield x_batch, [d_batch, o_batch, c_batch]
        lo  = hi
        hi  = min(hi + batch_size, n)


def orientation_loss(y_true, y_pred):
    """Cosine similarity loss over active orientation bins."""
    active   = tf.reduce_sum(tf.square(y_true), axis=2)       # (B, BIN)
    active   = tf.cast(tf.greater(active, 0.5), tf.float32)
    n_active = tf.reduce_sum(active, axis=1)                   # (B,)

    loss = -(y_true[:, :, 0] * y_pred[:, :, 0]
           + y_true[:, :, 1] * y_pred[:, :, 1])               # (B, BIN)
    loss = tf.reduce_sum(loss, axis=1) / (n_active + 1e-8)    # (B,)
    return tf.reduce_mean(loss)


def _l2_normalize(x):
    return tf.nn.l2_normalize(x, axis=2)


def build_model():
    """VGG-style backbone with dimension, orientation, and confidence heads."""
    inputs = Input(shape=(NORM_H, NORM_W, 3))

    # shared convolutional backbone
    x = Conv2D(64,  (3,3), activation='relu', padding='same', name='block1_conv1')(inputs)
    x = Conv2D(64,  (3,3), activation='relu', padding='same', name='block1_conv2')(x)
    x = MaxPooling2D((2,2), strides=(2,2), name='block1_pool')(x)

    x = Conv2D(128, (3,3), activation='relu', padding='same', name='block2_conv1')(x)
    x = Conv2D(128, (3,3), activation='relu', padding='same', name='block2_conv2')(x)
    x = MaxPooling2D((2,2), strides=(2,2), name='block2_pool')(x)

    x = Conv2D(256, (3,3), activation='relu', padding='same', name='block3_conv1')(x)
    x = Conv2D(256, (3,3), activation='relu', padding='same', name='block3_conv2')(x)
    x = Conv2D(256, (3,3), activation='relu', padding='same', name='block3_conv3')(x)
    x = MaxPooling2D((2,2), strides=(2,2), name='block3_pool')(x)

    x = Conv2D(512, (3,3), activation='relu', padding='same', name='block4_conv1')(x)
    x = Conv2D(512, (3,3), activation='relu', padding='same', name='block4_conv2')(x)
    x = Conv2D(512, (3,3), activation='relu', padding='same', name='block4_conv3')(x)
    x = MaxPooling2D((2,2), strides=(2,2), name='block4_pool')(x)

    x = Conv2D(512, (3,3), activation='relu', padding='same', name='block5_conv1')(x)
    x = Conv2D(512, (3,3), activation='relu', padding='same', name='block5_conv2')(x)
    x = Conv2D(512, (3,3), activation='relu', padding='same', name='block5_conv3')(x)
    x = MaxPooling2D((2,2), strides=(2,2), name='block5_pool')(x)

    x = Flatten()(x)

    # dimension head: predicts h, w, l residuals
    dimension = Dense(512)(x)
    dimension = LeakyReLU(alpha=0.1)(dimension)
    dimension = Dropout(0.5)(dimension)
    dimension = Dense(3)(dimension)
    dimension = LeakyReLU(alpha=0.1, name='dimension')(dimension)

    # orientation head: (cos, sin) unit vector per bin
    orientation = Dense(256)(x)
    orientation = LeakyReLU(alpha=0.1)(orientation)
    orientation = Dropout(0.5)(orientation)
    orientation = Dense(BIN * 2)(orientation)
    orientation = LeakyReLU(alpha=0.1)(orientation)
    orientation = Reshape((BIN, 2))(orientation)
    orientation = Lambda(_l2_normalize, name='orientation')(orientation)

    # confidence head: softmax over bins
    confidence = Dense(256)(x)
    confidence = LeakyReLU(alpha=0.1)(confidence)
    confidence = Dropout(0.5)(confidence)
    confidence = Dense(BIN, activation='softmax', name='confidence')(confidence)

    return Model(inputs, outputs=[dimension, orientation, confidence])


def train():
    print("Parsing annotations...")
    all_objs, dims_avg = parse_annotation(LABEL_DIR, IMAGE_DIR)
    print(f"  {len(all_objs)} valid objects found.")
    for cls, avg in dims_avg.items():
        if avg.sum() > 0:
            print(f"  {cls} mean [h,w,l]: {avg.round(3)}")

    encode_labels(all_objs, dims_avg)

    np.random.shuffle(all_objs)
    split      = int(0.9 * len(all_objs))
    train_objs = all_objs[:split]
    valid_objs = all_objs[split:]

    train_gen   = data_gen(train_objs, BATCH_SIZE, IMAGE_DIR)
    valid_gen   = data_gen(valid_objs, BATCH_SIZE, IMAGE_DIR)
    train_steps = min(STEPS_PER_EPOCH_CAP, int(np.ceil(len(train_objs) / BATCH_SIZE)))
    valid_steps = max(1, int(np.ceil(len(valid_objs) / BATCH_SIZE)))

    model = build_model()
    model.compile(
        optimizer=SGD(learning_rate=1e-4),
        loss={
            'dimension'  : 'mean_squared_error',
            'orientation': orientation_loss,
            'confidence' : 'mean_squared_error',
        },
        loss_weights={'dimension': 1.0, 'orientation': 1.0, 'confidence': 1.0},
    )

    callbacks = [
        EarlyStopping(monitor='val_loss', min_delta=0.001,
                      patience=EARLY_STOP_PATIENCE, mode='min', verbose=1),
        ModelCheckpoint(WEIGHTS_FILE, monitor='val_loss', save_best_only=True,
                        mode='min', verbose=1, save_freq='epoch'),
        TensorBoard(log_dir='./logs/', histogram_freq=0, write_graph=True),
    ]

    print(f"Training (max {MAX_EPOCHS} epochs, {train_steps} steps/epoch, early stop patience={EARLY_STOP_PATIENCE})")
    print(f"~{round(train_steps * 3 / 60)} min/epoch estimated on CPU")
    model.fit(
        train_gen,
        steps_per_epoch=train_steps,
        epochs=MAX_EPOCHS,
        verbose=1,
        validation_data=valid_gen,
        validation_steps=valid_steps,
        callbacks=callbacks,
    )

    serialisable = {k: v.tolist() for k, v in dims_avg.items()}
    with open(DIMS_AVG_FILE, 'w') as f:
        json.dump(serialisable, f, indent=2)
    print(f"Saved: {WEIGHTS_FILE}, {DIMS_AVG_FILE}")

    return model, dims_avg


if __name__ == '__main__':
    train()
