"""Routed ONNX solution for the Alfa Connectome competition: one fused ensemble per sequence type.

Every sequence belongs to one of four types, which its first rows identify. During the warm-up rows
(need_prediction false) the rows are only stored. On the first row that needs a prediction the type is read
from the stored rows, the model fine-tuned for that type is chosen and the stored rows are replayed through
it, so its recurrent state is exactly what it would be had it run from the first row. From then on every row
goes through that model. If the type is uncertain, the rows look unlike every known type, or the sequence had too
few warm-up rows, the general model (model.onnx) is used instead.

Only rows of the current sequence are used, and all state is reset when a new sequence starts.

All graphs map (features, *state) -> (prediction, *new_state) with the same state tensors, listed in
model.json. router.npz holds a softmax regression on the per-column mean, standard deviation and change
rate of the first rows (rounded to float16, as in its training data), plus the centre of each type in that
feature space and the largest distance from it that still counts as that type.
"""
from pathlib import Path
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent


class PredictionModel:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        meta = json.loads((HERE / "model.json").read_text())
        sessions = {}

        def session(name):
            if name not in sessions:
                sessions[name] = ort.InferenceSession(str(HERE / name), sess_options=options,
                                                      providers=["CPUExecutionProvider"])
            return sessions[name]

        self.general = session("model.onnx")
        self.routes = [session(name) for name in meta["routes"]]
        specs = meta["states"]
        self.state_names = [name for name, _ in specs]
        self.state_shapes = [tuple(shape) for _, shape in specs]
        self.output_names = ["prediction"] + [f"{name}_out" for name in self.state_names]
        shape = self.general.get_inputs()[0].shape
        self.feature_shape = tuple(shape) if all(isinstance(d, int) for d in shape) else (1, 1, -1)
        self.prev_f16 = bool(meta.get("prev_f16"))
        router = meta["router"]
        weights = np.load(HERE / router["file"])
        self.w, self.b = weights["W"].astype(np.float64), weights["b"].astype(np.float64)
        self.mu, self.sd = weights["mu"].astype(np.float64), weights["sd"].astype(np.float64)
        self.centres, self.max_distance = weights["C"].astype(np.float64), weights["thr"].astype(np.float64)
        self.rows_used = int(router["rows"])
        self.min_rows = int(router["min_rows"])
        self.min_confidence = float(router["min_confidence"])
        self.current_seq_ix = None
        self.session = None
        self.rows = []
        self.inputs = {}

    def _route(self):
        """The model for this sequence, from its stored warm-up rows."""
        if len(self.rows) < self.min_rows:
            return self.general
        x = np.stack(self.rows[:self.rows_used]).astype(np.float16).astype(np.float32)
        f = np.concatenate([x.mean(0), x.std(0), (np.diff(x, axis=0) != 0).mean(0)]).astype(np.float64)
        u = (f - self.mu) / self.sd
        z = u @ self.w + self.b
        if not np.isfinite(z).all():
            return self.general
        p = np.exp(z - z.max())
        p /= p.sum()
        k = int(p.argmax())
        if p[k] < self.min_confidence:
            return self.general
        # A sequence far from every known type (further than anything seen in training) is not routed.
        if ((u - self.centres[k]) ** 2).mean() > self.max_distance[k]:
            return self.general
        return self.routes[k]

    def _start(self, first_row):
        self.inputs = {name: np.zeros(shape, dtype=np.float32)
                       for name, shape in zip(self.state_names, self.state_shapes)}
        prev = first_row.reshape(1, -1)
        prev = prev.astype(np.float16).astype(np.float32) if self.prev_f16 else prev.copy()
        for name in self.state_names:
            if name.startswith("prev"):
                self.inputs[name] = prev

    def _step(self, row):
        self.inputs["features"] = row.reshape(self.feature_shape)
        outputs = self.session.run(self.output_names, self.inputs)
        for name, value in zip(self.state_names, outputs[1:]):
            self.inputs[name] = value
        return outputs[0]

    def predict(self, data_point):
        if data_point.seq_ix != self.current_seq_ix:
            self.current_seq_ix = data_point.seq_ix
            self.session = None
            self.rows = []
        row = np.asarray(data_point.state, dtype=np.float32)
        if self.session is None:
            if not data_point.need_prediction:
                self.rows.append(row.copy())  # warm-up rows are kept until the model is chosen
                return None
            self.session = self._route()
            self._start(self.rows[0] if self.rows else row)
            for stored in self.rows:
                self._step(stored)
            self.rows = []
        output = self._step(row)
        if not data_point.need_prediction:
            return None
        prediction = output.reshape(2)
        # Guard against any numerical blow-up: the scorer rejects nonfinite values.
        if not np.isfinite(prediction).all():
            prediction = np.nan_to_num(prediction, nan=0.0, posinf=0.0, neginf=0.0)
        return prediction.astype(np.float32)


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(HERE.parent))
    from utils import ScorerStepByStep

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    print(ScorerStepByStep(args.validation).score(PredictionModel()))
