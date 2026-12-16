"""Read-only compatibility check for the eight fixed historical references."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .plan6_audit import sha
from .training import Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--feature-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    # Historical Predictor retains its original method.* import path.
    sys.path.insert(0, str(args.root/"development/predict"))
    source = args.root/"development/predict/runs/shared/decoupled_20261205_03/models_frozen.json"
    rows = json.loads(source.read_text())["models"]
    rows = [r for r in rows if "/E5_lambda_0.0/IM/" in r["path"] or "/E6_lambda_0.0/ETF/" in r["path"]]
    if len(rows) != 8:
        raise ValueError("historical reference inventory differs")
    prediction, records = {}, []
    for index, item in enumerate(rows):
        folder = args.root/item["path"]
        if sha(folder/"complete.json") != item["complete_sha256"]:
            raise ValueError("historical reference manifest changed")
        predictor = Predictor(folder)
        symbol = predictor.metadata["symbol"]
        cache = args.feature_probe/f"{symbol}_2022-07-22_0.npz"
        with np.load(cache, allow_pickle=False) as features:
            x = features["x"][:128, :predictor.metadata["input_dim"]]
        y = predictor.predict(x)
        if y.shape != (128, 6) or not np.isfinite(y).all():
            raise ValueError("historical reference output contract")
        prediction[str(index)] = y
        records.append({"path": item["path"], "complete_sha256": item["complete_sha256"],
                        "input_sha256": sha(cache), "output_sha256": __import__("hashlib").sha256(y.tobytes()).hexdigest()})
    if args.compare:
        with np.load(args.compare/"predictions.npz", allow_pickle=False) as baseline:
            for key, values in prediction.items():
                np.testing.assert_array_equal(values, baseline[key])
    np.savez_compressed(args.output/"predictions.npz", **prediction)
    summary = {"passed": True, "executable": sys.executable, "references": records,
               "compared_to": str(args.compare) if args.compare else None,
               "model_manifest_sha256": sha(source), "predictions_sha256": sha(args.output/"predictions.npz")}
    (args.output/"complete.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({"passed": True, "reference_count": len(records), "compared": bool(args.compare)}))


if __name__ == "__main__":
    main()
