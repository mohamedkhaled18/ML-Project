import cv2
import numpy as np

from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from PIL import Image, ImageOps, ImageTk
from skimage.feature import hog

TITLE_FONT = ("Segoe UI", 13, "bold")
TOP_N = 5

def preprocess_image(image_rgb, image_size):
    resized = cv2.resize(
        image_rgb,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA
    )

    return resized.astype("float32") / 255.0


def get_hog(img):
    gray = cv2.cvtColor(
        (img * 255).astype("uint8"),
        cv2.COLOR_RGB2GRAY
    )

    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )


def get_color_hist(img, bins=16):
    hsv = cv2.cvtColor(
        (img * 255).astype("uint8"),
        cv2.COLOR_RGB2HSV
    )

    channel_ranges = [180, 256, 256]
    features = []

    for channel in range(3):
        hist, _ = np.histogram(
            hsv[:, :, channel],
            bins=bins,
            range=(0, channel_ranges[channel])
        )

        hist = hist.astype("float32")
        hist = hist / max(hist.sum(), 1)
        features.append(hist)

    return np.concatenate(features)


def extract_features(img, feature_set):
    raw_pixels = img.reshape(1, -1)

    hog_features = get_hog(img).reshape(1, -1)
    color_features = get_color_hist(img).reshape(1, -1)

    features = {
        "raw pixels": raw_pixels,
        "hog": hog_features,
        "color hist": color_features,
        "hog + color": np.hstack(
            (hog_features, color_features)
        ),
    }

    if feature_set not in features:
        raise ValueError(
            f"Unknown feature set in model info: {feature_set}"
        )

    return features[feature_set].astype("float32")


def get_class_name(class_index, classes):
    index = int(class_index)

    if index < 0 or index >= len(classes):
        raise ValueError(
            f"Invalid predicted class index: {index}"
        )

    return str(classes[index])


def predict_image(bundle, image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = preprocess_image(
        image,
        bundle["image_size"]
    )

    x = extract_features(
        image,
        bundle["feature_set"]
    )

    x = bundle["scaler"].transform(x)
    x = bundle["pca"].transform(x)

    classes = bundle["classes"]
    results = {}

    models = [
        ("logistic_regression", "Logistic Regression"),
        ("knn", "KNN Classifier"),
        ("voting", "Voting Classifier"),
    ]

    for key, title in models:
        model = bundle[key]

        predicted_index = model.predict(x)[0]
        predicted_label = get_class_name(
            predicted_index,
            classes
        )

        probabilities = model.predict_proba(x)[0]

        probs = {
            get_class_name(class_index, classes): float(probability)
            for class_index, probability in zip(
                model.classes_,
                probabilities
            )
        }

        results[title] = (predicted_label, probs)

    cluster = int(bundle["kmeans"].predict(x)[0])

    mapping = bundle["cluster_to_label"]

    if cluster not in mapping:
        raise ValueError(
            f"No label mapping found for cluster {cluster}"
        )

    kmeans_label = get_class_name(
        mapping[cluster],
        classes
    )

    results["K-Means"] = (kmeans_label, None)

    return results


class ImageTab(ttk.Frame):

    def __init__(self, parent, bundle):
        super().__init__(parent, padding=12)

        self.b = bundle
        self._pil = None
        self._photo = None
        self._resize_job = None

        self.columnconfigure((0, 1), weight=1, uniform="cols")
        self.rowconfigure(2, weight=1)

        ttk.Label(
            self,
            text="Flower Image Classification",
            font=TITLE_FONT
        ).grid(
            row=0,
            column=0,
            columnspan=2,
            sticky="w"
        )

        self.classes_lbl = ttk.Label(
            self,
            text="Classes: " + ", ".join(
                map(str, bundle["classes"])
            ),
            justify="left"
        )

        self.classes_lbl.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(2, 10)
        )

        self.bind(
            "<Configure>",
            lambda e: self.classes_lbl.config(
                wraplength=max(200, e.width - 40)
            ) if e.widget is self else None
        )

        left = ttk.Frame(self)

        left.grid(
            row=2,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )

        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)

        ttk.Button(
            left,
            text="Choose image...",
            command=self.choose
        ).grid(
            row=0,
            column=0,
            sticky="w",
            pady=(0, 8)
        )

        self.preview_box = ttk.Frame(left)

        self.preview_box.grid(
            row=1,
            column=0,
            sticky="nsew"
        )

        self.preview_box.grid_propagate(False)
        self.preview_box.columnconfigure(0, weight=1)
        self.preview_box.rowconfigure(0, weight=1)

        self.preview = ttk.Label(
            self.preview_box,
            anchor="center"
        )

        self.preview.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        self.preview_box.bind(
            "<Configure>",
            self._on_preview_resize
        )

        self.results = ttk.Frame(self)

        self.results.grid(
            row=2,
            column=1,
            sticky="nsew"
        )

        self.results.columnconfigure(0, weight=1)

        ttk.Label(
            self.results,
            text="Predictions will appear here.",
            foreground="gray"
        ).pack(
            anchor="w",
            pady=10
        )

    def choose(self):
        path = filedialog.askopenfilename(
            title="Choose a flower image",
            filetypes=[
                (
                    "Images",
                    "*.jpg *.jpeg *.png *.bmp *.webp"
                ),
                ("All files", "*.*")
            ]
        )

        if not path:
            return

        try:
            with Image.open(path) as img:
                img.load()
                self._pil = img.convert("RGB")

            self._render_preview()

            results = predict_image(self.b, path)

            self._show_results(results)

        except Exception as e:
            messagebox.showerror(
                "Could not classify this image",
                str(e)
            )

    def _on_preview_resize(self, _event=None):
        if self._resize_job:
            self.after_cancel(self._resize_job)

        self._resize_job = self.after(
            80,
            self._render_preview
        )

    def _render_preview(self):
        self._resize_job = None

        if self._pil is None:
            return

        w = self.preview_box.winfo_width()
        h = self.preview_box.winfo_height()

        if w < 20 or h < 20:
            return

        fitted = ImageOps.contain(
            self._pil,
            (w - 4, h - 4)
        )

        self._photo = ImageTk.PhotoImage(fitted)

        self.preview.config(image=self._photo)

    def _show_results(self, results):
        for widget in self.results.winfo_children():
            widget.destroy()

        for name, (label, probs) in results.items():

            box = ttk.LabelFrame(
                self.results,
                text=name,
                padding=8
            )

            box.pack(
                fill="x",
                pady=4
            )

            ttk.Label(
                box,
                text=f"Prediction: {label}",
                font=("Segoe UI", 11, "bold")
            ).pack(anchor="w")

            if probs:
                self._bars(box, probs)

            else:
                ttk.Label(
                    box,
                    text="Cluster-based prediction",
                    foreground="gray"
                ).pack(
                    anchor="w",
                    pady=(4, 0)
                )

    @staticmethod
    def _bars(parent, probs):
        top = sorted(
            probs.items(),
            key=lambda kv: kv[1],
            reverse=True
        )[:TOP_N]

        grid = ttk.Frame(parent)

        grid.pack(
            fill="x",
            pady=(4, 0)
        )

        grid.columnconfigure(1, weight=1)

        for i, (cls, probability) in enumerate(top):

            ttk.Label(
                grid,
                text=cls,
                width=14
            ).grid(
                row=i,
                column=0,
                sticky="w"
            )

            ttk.Progressbar(
                grid,
                maximum=1.0,
                value=float(probability)
            ).grid(
                row=i,
                column=1,
                sticky="ew",
                padx=6,
                pady=1
            )

            ttk.Label(
                grid,
                text=f"{probability * 100:5.1f}%"
            ).grid(
                row=i,
                column=2
            )
