---
title : Deploying a ML Model in Django
---

A trained text classifier becomes easier to explore when another program can send it a sentence and receive a prediction. Django can provide that interface: a URL receives the request, a view prepares the input, and the saved model supplies the prediction. This tutorial follows that path using the original five-class LSTM example.

This is a revised walkthrough of a 2019 example. The original TensorFlow/Keras environment and trained artifacts were not archived with the post. Use a supported Django release for a new application and a TensorFlow/Keras version compatible with your saved model. The [Django 2.2 documentation](https://docs.djangoproject.com/en/2.2/intro/tutorial01/) is linked where it explains the historical project structure; that release is no longer supported.

![A Django inference request passes through validation, tokenization, saved-model inference, and a JSON response]({{ "/img/technical/django-deployment/request-flow.svg" | relative_url }})

## Create the project and application

Begin in a Python virtual environment with Django and Django REST framework installed. The inference code also needs NumPy and the TensorFlow/Keras dependencies used for the classifier. Match those model dependencies to its training environment before trying to load the HDF5 artifact.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install django djangorestframework

django-admin startproject TextClassifier
cd TextClassifier
python manage.py startapp LstmClassifier
```

A Django project contains the settings and top-level URL configuration. An application contains a particular feature, here the classifier endpoint. The relevant files will be arranged as follows; `inference.py`, `saved_model`, and `Data` are added for this example.

```text
TextClassifier/
├── manage.py
├── TextClassifier/
│   ├── __init__.py
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
└── LstmClassifier/
    ├── __init__.py
    ├── apps.py
    ├── views.py
    ├── inference.py
    ├── saved_model/
    │   └── lstm.h5
    └── Data/
        ├── vocab
        └── word2id
```

Keep the generated Django applications in `INSTALLED_APPS` and add these two entries in `TextClassifier/settings.py`:

```python
INSTALLED_APPS += [
    "rest_framework",
    "LstmClassifier.apps.LstmClassifierConfig",
]
```

In `LstmClassifier/apps.py`, define the matching configuration class. Its purpose is to identify the application; the model loading belongs in a separate inference module.

```python
from django.apps import AppConfig


class LstmClassifierConfig(AppConfig):
    name = "LstmClassifier"
```

The dotted configuration path is how Django locates the application class. [Django application configuration](https://docs.djangoproject.com/en/2.2/ref/applications/).

## Load the trained artifacts

Place the trained `lstm.h5` file in `LstmClassifier/saved_model/` and its vocabulary artifacts in `LstmClassifier/Data/`. The original example stores `vocab` and `word2id` as pickle files. Load only artifacts you control and trust, because unpickling can execute code. [Python's pickle documentation](https://docs.python.org/3/library/pickle.html).

The following code in `LstmClassifier/inference.py` resolves paths relative to the application file and caches the loaded objects for subsequent requests in the same process. With multiple server workers, each process has its own cache and model copy. Loading with `compile=False` skips restoring a training configuration that inference does not need. [Keras model loading](https://www.tensorflow.org/api_docs/python/tf/keras/models/load_model).

```python
from functools import lru_cache
from pathlib import Path
import pickle
import re
import string

import numpy as np
from tensorflow.keras.models import load_model


APP_DIR = Path(__file__).resolve().parent
CLASSES = ("one", "two", "three", "four", "five")
INPUT_LENGTH = 10


@lru_cache(maxsize=1)
def get_artifacts():
    model = load_model(
        str(APP_DIR / "saved_model" / "lstm.h5"), compile=False
    )
    with (APP_DIR / "Data" / "vocab").open("rb") as stream:
        vocab = set(pickle.load(stream))
    with (APP_DIR / "Data" / "word2id").open("rb") as stream:
        word2id = pickle.load(stream)
    if "UNK" not in word2id:
        raise ValueError("The saved mapping must contain UNK.")
    return model, vocab, word2id
```

## Preserve the training-time preprocessing

The model expects integer token IDs, not the sentence string itself. The mapping, normalization rules, sequence length, padding convention, and class order all need to match training. The original code uses ten tokens and the `UNK` ID both for unknown words and for padding. Those conventions are retained here; changing to a separate padding ID would require checking how the model was trained.

Add the functions below to `inference.py`. The contraction rules follow the original listing's order. They are specific to this example and should be replaced by the exact preprocessing used for a different model.

```python
def normalize(text):
    text = text.strip().lower()
    text = re.sub(r"[?]+", " ? ", text)
    replacements = [
        (r"won't", "will not"),
        (r"n\'t", " not"),
        (r"n't", " not "),
        (r"\'re", " are"),
        (r"\'s", " is"),
        (r"\'d", " would"),
        (r"\'ll", " will"),
        (r"\'t", " not"),
        (r"\'ve", " have"),
        (r"\'m", " am"),
        (r"\'d've", " would have"),
        (r"\'d'y", " do you"),
    ]
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)
    punctuation = re.escape(string.punctuation.replace("?", ""))
    text = re.sub("[" + punctuation + "]+", " ", text)
    text = re.sub(r"[?]+", " ? ", text)
    return re.sub(r"\s+", " ", text).strip()


def encode_sentence(sentence, vocab, word2id):
    tokens = normalize(sentence).split()
    if not tokens:
        raise ValueError("The sentence must contain at least one token.")
    unknown = word2id["UNK"]
    ids = [
        word2id[token] if token in vocab else unknown
        for token in tokens[:INPUT_LENGTH]
    ]
    ids.extend([unknown] * (INPUT_LENGTH - len(ids)))
    return np.asarray([ids], dtype=np.int32)
```

The outer brackets in `np.asarray([ids])` create a batch containing one example, with shape `(1, 10)`. This is a small but important correction to the original view, which passed a plain sentence into a routine that expected a collection of sentences. A shape error at this boundary can make otherwise reasonable model code fail.

## Expose a prediction endpoint

In `LstmClassifier/views.py`, use REST framework's `APIView` and return a `Response`. The view checks that a sentence is supplied, prepares the batch, and calls the loaded model. This example expects the model to return five normalized class probabilities in the order recorded in `CLASSES`.

```python
import numpy as np
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from .inference import CLASSES, encode_sentence, get_artifacts


class Predict(APIView):
    def get(self, request):
        sentence = request.query_params.get("sentence")
        if not isinstance(sentence, str) or not sentence.strip():
            return Response(
                {"error": "Provide a non-empty sentence parameter."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        model, vocab, word2id = get_artifacts()
        try:
            batch = encode_sentence(sentence, vocab, word2id)
        except ValueError as error:
            return Response(
                {"error": str(error)},
                status=status.HTTP_400_BAD_REQUEST,
            )

        probabilities = np.asarray(model.predict(batch, verbose=0))
        if probabilities.shape != (1, len(CLASSES)):
            raise ValueError("Expected one probability per class.")
        scores = probabilities[0]
        if (
            not np.isfinite(scores).all()
            or np.any(scores < 0)
            or np.any(scores > 1)
            or not np.isclose(scores.sum(), 1.0, atol=1e-5)
        ):
            raise ValueError("The model must return normalized probabilities.")

        predicted = int(np.argmax(scores))
        return Response({
            "Class_Predicted": CLASSES[predicted],
            "Probability": float(scores[predicted]),
        })
```

If a different saved model returns logits, its output needs the appropriate probability conversion before this response contract can be used. The reported number is a model probability under that contract; it should not be read as a measured guarantee that the prediction is correct. REST framework handles the response rendering and request dispatch around the view. [APIView documentation](https://www.django-rest-framework.org/api-guide/views/).

Connect the view in `TextClassifier/urls.py`:

```python
from django.contrib import admin
from django.urls import path
from LstmClassifier.views import Predict


urlpatterns = [
    path("admin/", admin.site.urls),
    path("model/", Predict.as_view(), name="model-predict"),
]
```

## Run the local demonstration

Apply the database migrations needed by Django's installed applications, then start the development server on localhost:

```bash
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

Django migrations update the database schema. They do not compile, train, or load the machine-learning model. `makemigrations` is needed when changing Django database-model definitions; adding this inference endpoint alone does not require a new schema migration. [Django migrations](https://docs.djangoproject.com/en/2.2/topics/migrations/).

For a local request, URL-encode the sentence. One way is:

```bash
curl --get \
  --data-urlencode "sentence=any sentence" \
  http://127.0.0.1:8000/model/
```

The original post showed the following illustrative response. It is retained as an example of the JSON shape, not as a newly executed prediction:

```json
{
  "Class_Predicted": "two",
  "Probability": 0.963
}
```

The `runserver` command is a development server. A deployed application needs an appropriate application server and deployment configuration. [Django's development-server guidance](https://docs.djangoproject.com/en/2.2/intro/tutorial01/#the-development-server).

The main pieces are now visible: a stable URL, a view that validates and shapes input, a cached set of trained artifacts, and a response that converts the model output into ordinary JSON. TensorFlow Serving is another option for the inference backend when a separate model server fits the application; its [REST API](https://www.tensorflow.org/tfx/serving/api_rest) defines the request and response format for served models.

## Original implementation

The [original view gist](https://gist.github.com/spraphul/cc69aa7b9f36a4b77902e9ad5c13fe07) preserves the historical implementation. The readable listing above corrects its class-name typos, single-sentence batch handling, artifact paths, and model invocation while retaining the original vocabulary conventions and five class labels.
