import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, metrics, svm
from sklearn.model_selection import train_test_split
from PIL import Image


class DigitsClassifierService:
    def __init__(self):
        self.clf = None
        self.digits = None

    def train(self):
        self.digits = datasets.load_digits()

        n_samples = len(self.digits.images)
        data = self.digits.images.reshape((n_samples, -1))

        self.clf = svm.SVC(gamma=0.001)

        X_train, X_test, y_train, y_test = train_test_split(
            data, self.digits.target, test_size=0.5, shuffle=False
        )

        self.clf.fit(X_train, y_train)

        return X_train, X_test, y_train, y_test

    def predict_from_image(self, image_path):
        if self.clf is None:
            raise ValueError("Classifier not trained. Call train() first.")

        img = Image.open(image_path).convert("L")
        img = img.resize((8, 8), Image.Resampling.LANCZOS)

        img_array = np.array(img)
        img_array = 16 - (img_array / 255.0 * 16)
        img_array = img_array.astype(int)

        data = img_array.reshape(1, -1)
        prediction = self.clf.predict(data)

        return prediction[0], img_array

    def visualize_training_samples(self, num_samples=4):
        if self.digits is None:
            raise ValueError("Digits dataset not loaded. Call train() first.")

        _, axes = plt.subplots(nrows=1, ncols=num_samples, figsize=(10, 3))
        for ax, image, label in zip(axes, self.digits.images, self.digits.target):
            ax.set_axis_off()
            ax.imshow(image, cmap=plt.cm.gray_r, interpolation="nearest")
            ax.set_title("Training: %i" % label)
        plt.show()

    def visualize_predictions(self, X_test, num_samples=4):
        if self.clf is None:
            raise ValueError("Classifier not trained. Call train() first.")

        predicted = self.clf.predict(X_test[:num_samples])

        _, axes = plt.subplots(nrows=1, ncols=num_samples, figsize=(10, 3))
        for ax, image, prediction in zip(axes, X_test[:num_samples], predicted):
            ax.set_axis_off()
            image = image.reshape(8, 8)
            ax.imshow(image, cmap=plt.cm.gray_r, interpolation="nearest")
            ax.set_title(f"Prediction: {prediction}")
        plt.show()

    def show_classification_report(self, X_test, y_test):
        if self.clf is None:
            raise ValueError("Classifier not trained. Call train() first.")

        predicted = self.clf.predict(X_test)

        print(
            f"Classification report for classifier {self.clf}:\n"
            f"{metrics.classification_report(y_test, predicted)}\n"
        )

        return predicted

    def show_confusion_matrix(self, y_test, predicted):
        disp = metrics.ConfusionMatrixDisplay.from_predictions(y_test, predicted)
        disp.figure_.suptitle("Confusion Matrix")
        print(f"Confusion matrix:\n{disp.confusion_matrix}")
        plt.show()

        return disp.confusion_matrix

    def run_full_demo(self):
        print("Training classifier...")
        X_train, X_test, y_train, y_test = self.train()

        print("\nVisualizing training samples...")
        self.visualize_training_samples()

        print("\nVisualizing predictions...")
        self.visualize_predictions(X_test)

        print("\nShowing classification report...")
        predicted = self.show_classification_report(X_test, y_test)

        print("\nShowing confusion matrix...")
        cm = self.show_confusion_matrix(y_test, predicted)

        y_true = []
        y_pred = []

        for gt in range(len(cm)):
            for pred in range(len(cm)):
                y_true += [gt] * cm[gt][pred]
                y_pred += [pred] * cm[gt][pred]

        print(
            "Classification report rebuilt from confusion matrix:\n"
            f"{metrics.classification_report(y_true, y_pred)}\n"
        )
