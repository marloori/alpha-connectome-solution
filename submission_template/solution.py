"""Stateful recurrent ONNX solution for the Alfa Connectome competition.

model.onnx maps (features, *state) -> (prediction, *new_state); model.json
lists the state tensors and their shapes. State is updated on every row,
including warm-up rows, and reset whenever a new sequence starts.

Two-clock models also ship a fast graph with the same signature but without
the slow recurrent path, whose state it passes through. It runs on rows where
the i0 bid and ask price blocks do not both change: there the full graph holds
that state anyway, so both graphs give the same result. The test below
compares the raw float32 bytes of each block (5x faster than numpy reductions
on 11 values). It sees every change the full graph sees after rounding to
float16, plus some it does not (-0.0 vs 0.0, sub-float16 changes), which only
cost an unneeded full-graph run. NaN inputs are the exception, but they turn the
recurrent state into NaN anyway.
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
        self.session = ort.InferenceSession(str(HERE / "model.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        meta = json.loads((HERE / "model.json").read_text())
        specs = meta["states"]
        self.state_names = [name for name, _ in specs]
        self.state_shapes = [tuple(shape) for _, shape in specs]
        self.output_names = ["prediction"] + [f"{name}_out" for name in self.state_names]
        self.current_seq_ix = None
        self.inputs = {}
        # Fused graphs take the row as [1, F]; older graphs as [1, 1, F].
        shape = self.session.get_inputs()[0].shape
        self.feature_shape = tuple(shape) if all(isinstance(d, int) for d in shape) else (1, 1, -1)
        # Fused Hawkes graphs keep the previous row rounded to float16, as their events compare.
        self.prev_f16 = bool(meta.get("prev_f16"))
        fast = meta.get("fast_graph")
        self.fast_session = None
        if fast:
            self.fast_session = ort.InferenceSession(str(HERE / fast["file"]), sess_options=options,
                                                     providers=["CPUExecutionProvider"])
            (a0, a1), (b0, b1) = fast["event_blocks"]
            self.event_blocks = (slice(a0, a1), slice(b0, b1))
        self.last_blocks = (None, None)

    def _reset(self, first_row):
        self.inputs = {name: np.zeros(shape, dtype=np.float32)
                       for name, shape in zip(self.state_names, self.state_shapes)}
        # Difference features treat the first row as its own predecessor,
        # matching training (zero difference at step 0).
        prev = first_row.reshape(1, -1)
        prev = prev.astype(np.float16).astype(np.float32) if self.prev_f16 else prev.copy()
        for name in self.state_names:
            if name.startswith("prev"):
                self.inputs[name] = prev
        if self.fast_session is not None:  # the first row has no event, as in the graph
            self.last_blocks = tuple(first_row.reshape(-1)[b].tobytes() for b in self.event_blocks)

    def predict(self, data_point):
        state = np.asarray(data_point.state, dtype=np.float32).reshape(self.feature_shape)
        if data_point.seq_ix != self.current_seq_ix:
            self.current_seq_ix = data_point.seq_ix
            self._reset(state)
        self.inputs["features"] = state
        session = self.session
        if self.fast_session is not None:
            row = state.reshape(-1)
            blocks = (row[self.event_blocks[0]].tobytes(), row[self.event_blocks[1]].tobytes())
            if blocks[0] == self.last_blocks[0] or blocks[1] == self.last_blocks[1]:
                session = self.fast_session
            self.last_blocks = blocks
        outputs = session.run(self.output_names, self.inputs)
        for name, value in zip(self.state_names, outputs[1:]):
            self.inputs[name] = value
        if not data_point.need_prediction:
            return None
        prediction = outputs[0].reshape(2)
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
