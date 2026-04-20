import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from scipy.ndimage import rotate
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix


(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Train:", x_train.shape, y_train.shape)
print("Test :", x_test.shape, y_test.shape)

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

num_classes = 10

model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    x_train, y_train,
    validation_split=0.1,
    epochs=5,
    batch_size=128,
    verbose=1
)

test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}")
print(f"Test loss:     {test_loss:.4f}")


plt.figure()
plt.plot(history.history["accuracy"], label="train acc")
plt.plot(history.history["val_accuracy"], label="val acc")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Acc")
plt.legend()
plt.savefig('accuracy.png')
plt.close()

plt.figure()
plt.plot(history.history["loss"], label="train loss")
plt.plot(history.history["val_loss"], label="val loss")
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig('loss.png')
plt.close()


y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)

print("\nClassification report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix:\n", cm)

plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].squeeze(), cmap="gray")
    plt.title(f"true={y_test[i]}, pred={y_pred[i]}")
    plt.axis("off")
plt.tight_layout()
plt.savefig('test_samples.png')
plt.close()



# 4. ROF denoising 
def denoise_rof(im, U_init=None, tolerance=0.1, tau=0.125, tv_weight=100):
    """
    ROF denoising.
    im - вхідне зображення у форматі float32, значення [0..1]
    U_init - початкове наближення
    tolerance - критерій зупинки
    tau - крок
    tv_weight - вага TV-регуляризації
    """
    m, n = im.shape

    if U_init is None:
        U = im.copy()
    else:
        U = U_init.copy()

    Px = im.copy()
    Py = im.copy()
    error = 1.0

    while error > tolerance:
        Uold = U.copy()

        # градієнти U
        GradUx = np.roll(U, -1, axis=1) - U
        GradUy = np.roll(U, -1, axis=0) - U

        # оновлення двоїстих змінних
        Px_new = Px + (tau / tv_weight) * GradUx
        Py_new = Py + (tau / tv_weight) * GradUy
        NormNew = np.maximum(1.0, np.sqrt(Px_new**2 + Py_new**2))

        Px = Px_new / NormNew
        Py = Py_new / NormNew

        # дивергенція
        RxPx = np.roll(Px, 1, axis=1)
        RyPy = np.roll(Py, 1, axis=0)

        DivP = (Px - RxPx) + (Py - RyPy)

        # оновлення U
        U = im + tv_weight * DivP

        error = np.linalg.norm(U - Uold) / np.sqrt(n * m)

    return U


def preprocess_handwritten_image(image_path, target_size=28, canvas_size=28):
    """
    Підготовка фото рукописної цифри:
    1) grayscale
    2) інверсія при потребі
    3) ROF денойзинг
    4) бінаризація
    5) обрізка по контуру цифри
    6) масштабування зі збереженням пропорцій
    7) центрування на полотні 28x28
    """
    # відкриваємо зображення
    img = Image.open(image_path).convert("L")
    img = np.array(img).astype("float32") / 255.0

    # інверсія, якщо фон білий
    img = 1.0 - img

    img_denoised = denoise_rof(img, tolerance=0.01, tau=0.125, tv_weight=30)

    img_denoised = img_denoised - img_denoised.min()
    if img_denoised.max() > 0:
        img_denoised = img_denoised / img_denoised.max()

    coords = np.argwhere(img_denoised > 0.1)
    if len(coords) == 0:
        final_img = np.zeros((canvas_size, canvas_size), dtype=np.float32)
        return final_img, img, img_denoised

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    cropped = img_denoised[y0:y1, x0:x1]

    pil_cropped = Image.fromarray((cropped * 255).astype(np.uint8))
    w, h = pil_cropped.size

    if w > h:
        new_w = 20
        new_h = max(1, int(h * (20.0 / w)))
    else:
        new_h = 20
        new_w = max(1, int(w * (20.0 / h)))

    pil_resized = pil_cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # розміщення по центру на 28x28
    canvas = Image.new("L", (canvas_size, canvas_size), 0)
    left = (canvas_size - new_w) // 2
    top = (canvas_size - new_h) // 2
    canvas.paste(pil_resized, (left, top))

    final_img = np.array(canvas).astype("float32") / 255.0

    return final_img, img, img_denoised


def predict_with_rotations(model, image_28x28, angles=None):
    """
    Послідовно обертає зображення та знаходить
    найімовірніший варіант цифри.
    """
    if angles is None:
        angles = [-20, -15, -10, -5, 0, 5, 10, 15, 20]

    best_digit = None
    best_prob = -1
    best_angle = 0
    best_rotated = None
    all_results = []

    for angle in angles:
        rotated_img = rotate(
            image_28x28,
            angle=angle,
            reshape=False,
            order=1,
            mode="constant",
            cval=0.0
        )

        rotated_img = np.clip(rotated_img, 0, 1)
        input_img = rotated_img.reshape(1, 28, 28, 1).astype("float32")

        probs = model.predict(input_img, verbose=0)[0]
        pred_digit = np.argmax(probs)
        pred_prob = probs[pred_digit]

        all_results.append((angle, pred_digit, pred_prob))

        if pred_prob > best_prob:
            best_prob = pred_prob
            best_digit = pred_digit
            best_angle = angle
            best_rotated = rotated_img

    return best_digit, best_prob, best_angle, best_rotated, all_results


def process_folder(folder_path, model):
    """
    Очікується папка з фото рукописних цифр.
    Наприклад:
    handwritten_digits/
        0_1.jpg
        3_2.jpg
        7_1.png
    """
    supported_ext = (".png", ".jpg", ".jpeg", ".bmp")
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(supported_ext)]

    if not files:
        print(f"У папці {folder_path} не знайдено зображень.")
        return

    for filename in files:
        path = os.path.join(folder_path, filename)

        final_img, original_img, denoised_img = preprocess_handwritten_image(path)

        best_digit, best_prob, best_angle, best_rotated, all_results = predict_with_rotations(
            model, final_img
        )

        print(f"\nФайл: {filename}")
        print(f"Найімовірніша цифра: {best_digit}")
        print(f"Ймовірність: {best_prob:.4f}")
        print(f"Найкращий кут повороту: {best_angle}°")

        print("Результати по кутах:")
        for angle, digit, prob in all_results:
            print(f"  angle={angle:>3}° -> digit={digit}, prob={prob:.4f}")

        plt.figure(figsize=(12, 3))

        plt.subplot(1, 4, 1)
        plt.imshow(original_img, cmap="gray")
        plt.title("Оригінал")
        plt.axis("off")

        plt.subplot(1, 4, 2)
        plt.imshow(denoised_img, cmap="gray")
        plt.title("Після ROF")
        plt.axis("off")

        plt.subplot(1, 4, 3)
        plt.imshow(final_img, cmap="gray")
        plt.title("28x28")
        plt.axis("off")

        plt.subplot(1, 4, 4)
        plt.imshow(best_rotated, cmap="gray")
        plt.title(f"Pred={best_digit}\nangle={best_angle}°")
        plt.axis("off")

        plt.tight_layout()
        plt.savefig(f'{filename}_result.png')
        plt.close()


folder = "handwritten_digits"

if os.path.exists(folder):
    process_folder(folder, model)
else:
    print(f"\nПапка '{folder}' не знайдена.")
    print("Створи папку handwritten_digits і поклади туди фото рукописних цифр.")