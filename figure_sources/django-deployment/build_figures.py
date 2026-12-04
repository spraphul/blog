"""Schematic of an inference-only Django request, not a deployment benchmark."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legacy_svg import Diagram

d = Diagram(660, 'A text-classification request through Django',
    'An HTTP request is validated, preprocessed with the training vocabulary, passed through a previously trained model, and converted into a JSON response. Each worker caches its own loaded model.',
    'Sources: Django 2.2 URL dispatcher and application documentation; original author implementation https://gist.github.com/spraphul/cc69aa7b9f36a4b77902e9ad5c13fe07')
for y,label in [(35,'HTTP request: sentence'),(155,'Validate and tokenize'),(275,'Map tokens → pad sequence'),(395,'Run the saved model'),(515,'JSON: class and probability')]:
    d.box(200,y,500,75,label)
    if y<515:d.path(f'M450 {y+75}V{y+120}')
d.text(450, 640, 'Reuse the loaded model within each server worker.', fill='#bcbcbc')
d.save('django-deployment','request-flow.svg')
