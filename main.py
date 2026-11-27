import argparse
import csv
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

THRESHOLD = 0.65

def normalize(text):
    return ' '.join(re.findall(r'[^\W_]+', text.lower()))

def similarity(a, b):
    texts = [normalize(a), normalize(b)]
    if not all(texts):
        return 0.0
    if max(map(len, texts)) < 2:
        return float(texts[0] == texts[1])
    vectors = TfidfVectorizer(analyzer='char', ngram_range=(2, 3), use_idf=False).fit_transform(texts)
    return float(cosine_similarity(vectors[0], vectors[1])[0, 0])

def test():
    with Path(__file__).with_name('pairs.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    expected, predicted = [], []
    for i, row in enumerate(rows, 1):
        score = similarity(row['text1'], row['text2'])
        actual = int(row['label'])
        prediction = int(score >= THRESHOLD)
        expected.append(actual)
        predicted.append(prediction)
        print(f'{i:02d}. {score:.3f} | expected={actual} predicted={prediction}')
    print(f'Accuracy: {accuracy_score(expected, predicted):.2%}')
    print(f'Precision: {precision_score(expected, predicted, zero_division=0):.2%}')
    print(f'Recall: {recall_score(expected, predicted, zero_division=0):.2%}')
    print(f'F1: {f1_score(expected, predicted, zero_division=0):.2%}')
    print('Confusion matrix (labels 0, 1):')
    print(confusion_matrix(expected, predicted, labels=[0, 1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Детектор на сходни текстове')
    parser.add_argument('--compare', nargs=2, metavar=('TEXT1', 'TEXT2'))
    args = parser.parse_args()
    if args.compare:
        score = similarity(*args.compare)
        print(f'Сходство: {score:.2%}')
        print('Сходни текстове' if score >= THRESHOLD else 'Различни текстове')
    else:
        test()
