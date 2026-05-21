from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

class SentimentModel:
    def __init__(self, max_features=500):
        self.tfidf = TfidfVectorizer(max_features=max_features)
        self.le = LabelEncoder()
        self.lr_model = LogisticRegression(max_iter=1000)
        self.svm_model = SVC(kernel='linear', probability=True)

    def prepare_features(self, texts, labels):
        X = self.tfidf.fit_transform(texts).toarray()
        y = self.le.fit_transform(labels)
        return X, y

    def train(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.lr_model.fit(X_train, y_train)
        self.svm_model.fit(X_train, y_train)
        return X_train, X_test, y_train, y_test

    def evaluate(self, X_test, y_test):
        lr_preds = self.lr_model.predict(X_test)
        svm_preds = self.svm_model.predict(X_test)
        lr_acc = accuracy_score(y_test, lr_preds) * 100
        svm_acc = accuracy_score(y_test, svm_preds) * 100
        return {
            'lr_preds': lr_preds,
            'svm_preds': svm_preds,
            'lr_acc': lr_acc,
            'svm_acc': svm_acc
        }

    def get_class_names(self):
        return self.le.classes_

    def predict(self, text, model_name="lr"):
        vec = self.tfidf.transform([text]).toarray()
        if model_name == "lr":
            pred = self.lr_model.predict(vec)[0]
            proba = self.lr_model.predict_proba(vec)[0]
        else:
            pred = self.svm_model.predict(vec)[0]
            proba = self.svm_model.predict_proba(vec)[0]
        label = self.le.inverse_transform([pred])[0]
        conf = max(proba) * 100
        return label, conf
