
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit
import os
import json
import sqlite3
import csv
import io
import joblib
import pandas as pd
from train_model import FIELDS, ROOT

DB = ROOT / 'history.db'
PUBLIC_DEMO = "PORT" in os.environ


def connect():
    db = sqlite3.connect(DB)
    db.execute(
        'CREATE TABLE IF NOT EXISTS history('
        'id INTEGER PRIMARY KEY, '
        'created TEXT DEFAULT CURRENT_TIMESTAMP, '
        'inputs TEXT, probability REAL, prediction TEXT)'
    )
    return db


def predict(values, model):
    clean = {}

    for k, (_, lo, hi) in FIELDS.items():
        v = float(values[k])

        if not lo <= v <= hi:
            raise ValueError(f'{k} must be between {lo} and {hi}')

        if k in ('internships', 'projects', 'certifications', 'backlogs'):
            if not v.is_integer():
                raise ValueError(f'{k} must be a whole number')

        clean[k] = v

    x = pd.DataFrame([clean])
    probability = float(model.predict_proba(x)[0, 1])
    label = 'Placed' if model.predict(x)[0] else 'Not Placed'

    tips = [
        tip for condition, tip in [
            (clean['cgpa'] < 7,
             'Strengthen academic fundamentals and CGPA.'),

            (clean['coding'] < 70,
             'Practice data structures and coding regularly.'),

            (clean['communication'] < 70,
             'Practice mock interviews and communication.'),

            (clean['aptitude'] < 70,
             'Solve quantitative and logical aptitude exercises.'),

            (clean['technical'] < 70,
             'Review core technical concepts.'),

            (clean['internships'] < 2,
             'Explore relevant internship opportunities.'),

            (clean['projects'] < 3,
             'Build practical portfolio projects.'),

            (clean['backlogs'] > 0,
             'Prioritize clearing active backlogs.')
        ] if condition
    ]

    return clean, probability, label, tips or [
        'Maintain your skills and practice interviews.'
    ]


class Handler(BaseHTTPRequestHandler):

    def send(self, body, status=200,
             kind='application/json', extra=None):

        if isinstance(body, (dict, list)):
            body = json.dumps(body)

        if isinstance(body, str):
            body = body.encode()

        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))

        if extra:
            self.send_header(*extra)

        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):

        path = urlsplit(self.path).path

        if path == '/':
            return self.send(
                (ROOT / 'templates/index.html').read_bytes(),
                kind='text/html; charset=utf-8'
            )

        if path in ['/static/style.css', '/static/app.js']:
            return self.send(
                (ROOT / path[1:]).read_bytes(),
                kind='text/css' if path.endswith('css')
                else 'application/javascript'
            )

        if path == '/api/metrics':
            return self.send(
                (ROOT / 'models/metrics.json').read_bytes()
            )

        if path == '/api/fields':
            return self.send(FIELDS)

        if path in ['/api/history', '/api/export']:

            if PUBLIC_DEMO:
                if path == '/api/history':
                    return self.send([])

                return self.send(
                    {'error': 'History disabled in public demo'},
                    403
                )

            with connect() as db:
                rows = db.execute(
                    'SELECT id,created,inputs,probability,prediction '
                    'FROM history ORDER BY id DESC'
                ).fetchall()

            data = [
                dict(
                    id=r[0],
                    created=r[1],
                    inputs=json.loads(r[2]),
                    probability=r[3],
                    prediction=r[4]
                )
                for r in rows
            ]

            if path == '/api/history':
                return self.send(data)

            s = io.StringIO()
            w = csv.writer(s)

            w.writerow([
                'id', 'created', *FIELDS,
                'probability', 'prediction'
            ])

            w.writerows([
                [
                    r['id'],
                    r['created'],
                    *[r['inputs'][k] for k in FIELDS],
                    r['probability'],
                    r['prediction']
                ]
                for r in data
            ])

            return self.send(
                s.getvalue(),
                kind='text/csv',
                extra=(
                    'Content-Disposition',
                    'attachment; filename=history.csv'
                )
            )

        self.send({'error': 'Not found'}, 404)

    def do_POST(self):

        path = urlsplit(self.path).path

        try:
            length = int(
                self.headers.get('Content-Length', 0)
            )

            if length < 0 or length > 10000:
                raise ValueError('Invalid request size')

            data = json.loads(self.rfile.read(length))

            if path == '/api/predict':

                clean, p, label, tips = predict(
                    data, self.server.model
                )

                if not PUBLIC_DEMO:
                    with connect() as db:
                        db.execute(
                            'INSERT INTO history'
                            '(inputs,probability,prediction) '
                            'VALUES(?,?,?)',
                            (json.dumps(clean), p, label)
                        )

                return self.send(
                    dict(
                        probability=p,
                        prediction=label,
                        tips=tips
                    )
                )

            if path == '/api/delete':

                if PUBLIC_DEMO:
                    return self.send(
                        {'error': 'Disabled in public demo'},
                        403
                    )

                with connect() as db:
                    db.execute(
                        'DELETE FROM history WHERE id=?',
                        (int(data['id']),)
                    )

                return self.send({'ok': True})

            self.send({'error': 'Not found'}, 404)

        except (ValueError, KeyError, TypeError, OverflowError) as e:
            self.send({'error': str(e)}, 400)


def main():

    port = int(os.environ.get("PORT", 5000))

    host = (
        "0.0.0.0"
        if PUBLIC_DEMO
        else "127.0.0.1"
    )

    server = ThreadingHTTPServer((host, port), Handler)

    server.model = joblib.load(
        ROOT / "models/model.joblib"
    )

    print("=" * 50)
    print("PLACEMENT COMPASS")
    print("Student Placement Prediction Using ML")
    print("=" * 50)
    print(f"Server running on port {port}")

    server.serve_forever()


if __name__ == "__main__":
    main()
