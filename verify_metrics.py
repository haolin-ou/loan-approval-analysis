"""Exercise the preserved notebook evaluation cell without fitting models."""
import json
import math
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent


class Row(dict):
    __getattr__ = dict.__getitem__


class Counts:
    def __init__(self, values):
        self.values = values

    def groupBy(self, *columns):
        assert columns == ('label', 'prediction')
        return self

    def count(self):
        return self

    def collect(self):
        return [Row(label=a, prediction=b, count=n)
                for (a, b), n in zip([(0, 0), (0, 1), (1, 0), (1, 1)], self.values)
                if n]


def main():
    historical = json.loads((ROOT / 'evidence/historical-metrics.json').read_text())
    predictions = {r['model']: Counts([r[k] for k in ['tn', 'fp', 'fn', 'tp']])
                   for r in historical['results']}
    predictions['Synthetic all-negative edge case'] = Counts([4, 0, 0, 0])
    notebook = json.loads((ROOT / 'analysis.ipynb').read_text(encoding='utf8'))
    cells = [c for c in notebook['cells'] if c['cell_type'] == 'code'
             and 'for name, pred in predictions.items()' in ''.join(c['source'])]
    assert len(cells) == 1
    ns = {'predictions': predictions, 'pd': pd, 'display': lambda x: None}
    exec(compile(''.join(cells[0]['source']), 'preserved-evaluation-cell', 'exec'), ns)
    mapping = {'Accuracy': 'accuracy', 'Precision_Y': 'precision_y',
               'Recall_Y': 'recall_y', 'F1_Y': 'f1_y', 'Balanced_Accuracy': 'balanced_accuracy'}
    for actual, expected in zip(ns['results'][:3], historical['results'], strict=True):
        assert actual['Model'] == expected['model']
        for key, source_key in mapping.items():
            assert math.isclose(actual[key], expected[source_key], abs_tol=1e-12)
        assert actual['FP'] == expected['fp'] and actual['FN'] == expected['fn']
    edge = ns['results'][-1]
    assert edge['Accuracy'] == 1 and edge['F1_Y'] == 0
    assert edge['Precision_Y'] == 0 and edge['Recall_Y'] == 0
    assert edge['Balanced_Accuracy'] == .5  # Preserved zero-denominator convention.
    report = {'passed': True, 'historical_matrices_checked': 3,
              'zero_denominator_edge_case': 'pass', 'models_trained': False,
              'scope': 'Original metric code against stored aggregate counts using a Spark-result stub; no model or preprocessing validation'}
    (ROOT / 'evidence/metric-verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
