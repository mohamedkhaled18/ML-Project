
import re
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np

TITLE_FONT = ("Segoe UI", 13, "bold")
ARABIC_FONT = ("Segoe UI", 12)
TOP_N = 5

arabic_stopwords = None

DIACRITICS = [
    "\u064B", "\u064C", "\u064D", "\u064E",
    "\u064F", "\u0650", "\u0651", "\u0652",
    "\u0670"
]


def normalize_arabic(text):

    for d in DIACRITICS:
        text = text.replace(d, "")

    text = text.replace("\u0640", "")
    text = text.replace("\u0623", "\u0627")
    text = text.replace("\u0625", "\u0627")
    text = text.replace("\u0622", "\u0627")
    text = text.replace("\u0649", "\u064A")

    return text


def _get_stopwords():

    global arabic_stopwords

    if arabic_stopwords is None:

        import nltk
        from nltk.corpus import stopwords

        try:
            words = stopwords.words("arabic")

        except LookupError:
            nltk.download("stopwords", quiet=True)
            words = stopwords.words("arabic")

        arabic_stopwords = {
            normalize_arabic(word)
            for word in words
        }

    return arabic_stopwords


def clean_text(text):

    stop = _get_stopwords()

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = normalize_arabic(text)

    text = text.lower()

    text = re.sub(r"\d+", " ", text)

    text = re.sub(
        r"[^\u0621-\u064Aa-z\s]",
        " ",
        text
    )

    kept_words = [
        word
        for word in text.split()
        if word not in stop
    ]

    return " ".join(kept_words)


def predict_text(bundle, raw_text):

    cleaned = clean_text(raw_text)

    if not cleaned.strip():
        return cleaned, {}

    x = bundle["tfidf"].transform([cleaned])

    lr = bundle["logistic_regression"]
    svm = bundle["linear_svm"]

    results = {}

    lr_prediction = str(lr.predict(x)[0])

    lr_probs = dict(
        zip(
            map(str, lr.classes_),
            lr.predict_proba(x)[0]
        )
    )

    results["Logistic Regression"] = (
        lr_prediction,
        lr_probs
    )

    svm_prediction = str(svm.predict(x)[0])

    scores = np.ravel(svm.decision_function(x))

    if len(svm.classes_) == 2:
        scores = np.array([-scores[0], scores[0]])

    svm_scores = dict(
        zip(
            map(str, svm.classes_),
            scores
        )
    )

    results["Linear SVM"] = (
        svm_prediction,
        svm_scores
    )

    return cleaned, results


class TextTab(ttk.Frame):

    def __init__(self, parent, bundle):

        super().__init__(parent, padding=12)

        required_keys = [
            "tfidf",
            "logistic_regression",
            "linear_svm",
            "classes"
        ]

        missing = [
            key
            for key in required_keys
            if key not in bundle
        ]

        if missing:
            raise ValueError(
                f"Missing model bundle keys: {missing}"
            )

        self.b = bundle
        self._wrapped = []

        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=2)
        self.rowconfigure(5, weight=3)

        ttk.Label(
            self,
            text="Classify an Arabic news article",
            font=TITLE_FONT
        ).grid(
            row=0,
            column=0,
            sticky="w"
        )

        categories = ", ".join(
            map(str, bundle["classes"])
        )

        self.cats_lbl = ttk.Label(
            self,
            text="Categories: " + categories,
            justify="left"
        )

        self.cats_lbl.grid(
            row=1,
            column=0,
            sticky="w",
            pady=(2, 6)
        )

        best_model = bundle.get(
            "best_model_name",
            "Not available"
        )

        self.best_lbl = ttk.Label(
            self,
            text=f"Best model on validation set: {best_model}",
            font=("Segoe UI", 10, "bold"),
            foreground="green"
        )

        self.best_lbl.grid(
            row=2,
            column=0,
            sticky="w",
            pady=(0, 10)
        )

        input_frame = ttk.Frame(self)

        input_frame.grid(
            row=3,
            column=0,
            sticky="nsew"
        )

        input_frame.columnconfigure(0, weight=1)
        input_frame.rowconfigure(0, weight=1)

        self.text = tk.Text(
            input_frame,
            height=4,
            wrap="word",
            font=ARABIC_FONT
        )

        self.text.tag_configure(
            "rtl",
            justify="right"
        )

        self.text.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        scrollbar = ttk.Scrollbar(
            input_frame,
            orient="vertical",
            command=self.text.yview
        )

        scrollbar.grid(
            row=0,
            column=1,
            sticky="ns"
        )

        self.text.config(
            yscrollcommand=scrollbar.set
        )

        self.text.bind(
            "<KeyRelease>",
            self._align_right
        )

        buttons = ttk.Frame(self)

        buttons.grid(
            row=4,
            column=0,
            sticky="w",
            pady=8
        )

        ttk.Button(
            buttons,
            text="Classify text",
            command=self.classify
        ).pack(side="left")

        ttk.Button(
            buttons,
            text="Clear",
            command=self.clear
        ).pack(
            side="left",
            padx=8
        )

        self.results = ttk.Frame(self)

        self.results.grid(
            row=5,
            column=0,
            sticky="nsew"
        )

        self.results.columnconfigure(
            (0, 1),
            weight=1,
            uniform="models"
        )

        self.bind(
            "<Configure>",
            self._on_resize
        )

    def _on_resize(self, event):

        if event.widget is not self:
            return

        self.cats_lbl.config(
            wraplength=max(200, event.width - 40)
        )

        for label in self._wrapped:

            if label.winfo_exists():

                label.config(
                    wraplength=max(200, event.width - 60)
                )

    def _align_right(self, _event=None):

        self.text.tag_add(
            "rtl",
            "1.0",
            "end"
        )

    def _clear_results(self):

        for widget in self.results.winfo_children():
            widget.destroy()

        self._wrapped = []

    def clear(self):

        self.text.delete(
            "1.0",
            "end"
        )

        self._clear_results()

    def classify(self):

        raw_text = self.text.get(
            "1.0",
            "end"
        ).strip()

        if not raw_text:

            messagebox.showinfo(
                "Classify text",
                "Please enter some text first."
            )

            return

        try:

            cleaned, results = predict_text(
                self.b,
                raw_text
            )

        except Exception as e:

            messagebox.showerror(
                "Prediction failed",
                str(e)
            )

            return

        self._clear_results()

        if not results:

            messagebox.showwarning(
                "Classify text",
                "After cleaning, no words are left. Try a longer text."
            )

            return

        for col, (name, (label, scores)) in enumerate(
            results.items()
        ):

            box = ttk.LabelFrame(
                self.results,
                text=name,
                padding=8
            )

            box.grid(
                row=0,
                column=col,
                sticky="nsew",
                padx=(0, 6) if col == 0 else (6, 0),
                pady=4
            )

            ttk.Label(
                box,
                text=f"Prediction: {label}",
                font=("Segoe UI", 11, "bold")
            ).pack(anchor="w")

            self._scores(
                box,
                scores,
                is_probability=(name == "Logistic Regression")
            )

        cleaned_box = ttk.LabelFrame(
            self.results,
            text="Cleaned text the model actually saw",
            padding=8
        )

        cleaned_box.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=4
        )

        shown = (
            cleaned
            if len(cleaned) <= 400
            else cleaned[:400] + " ..."
        )

        label = ttk.Label(
            cleaned_box,
            text=shown,
            font=ARABIC_FONT,
            justify="right",
            anchor="e",
            wraplength=max(
                200,
                self.winfo_width() - 60
            )
        )

        label.pack(fill="x")

        self._wrapped.append(label)

    @staticmethod
    def _scores(parent, scores, is_probability):

        top = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )[:TOP_N]

        grid = ttk.Frame(parent)

        grid.pack(
            fill="x",
            pady=(4, 0)
        )

        grid.columnconfigure(
            1,
            weight=1
        )

        for i, (cls, score) in enumerate(top):

            ttk.Label(
                grid,
                text=cls,
                width=14
            ).grid(
                row=i,
                column=0,
                sticky="w"
            )

            if is_probability:

                ttk.Progressbar(
                    grid,
                    maximum=1.0,
                    value=float(score)
                ).grid(
                    row=i,
                    column=1,
                    sticky="ew",
                    padx=6,
                    pady=1
                )

                ttk.Label(
                    grid,
                    text=f"{score * 100:5.1f}%"
                ).grid(
                    row=i,
                    column=2
                )

            else:

                ttk.Label(
                    grid,
                    text=f"score: {score:+.3f}"
                ).grid(
                    row=i,
                    column=1,
                    sticky="w",
                    padx=6
                )