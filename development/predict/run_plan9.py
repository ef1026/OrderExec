"""Plan9 forecast worker API. The experiment coordinator owns partition commits."""
from pathlib import Path
from tempfile import TemporaryDirectory

from .common.plan9_data import FOLDS, check_dates, prepare


CANDIDATES = {
    "IM": (("P0", "ridge", "T1", "W0"), ("P1", "transformer", "T1", "W0"),
           ("P2", "gru", "T1", "W0"), ("P3", "mlp", "T2", "W0"),
           ("P4", "lightgbm", "T3", "W0"), ("MLP_J", "mlp", "T0-J", "W0"),
           ("LSTM", "lstm", "T1", "W0")),
    "ETF": (("P0", "ridge", "T1", "W0"), ("P1", "lightgbm", "T3", "W0"),
            ("P2", "lightgbm", "T1", "W0"), ("P3", "lightgbm", "T1", "W3"),
            ("P4", "xgboost", "T1", "W0")),
}


def tasks(symbol, fold):
    if fold not in FOLDS:
        raise ValueError(f"unregistered fold {fold}")
    return [dict(symbol=symbol, fold=fold, route=route, family=family, mode=mode, window=window,
                 config="A", pack="P2", seed=seed, source=route if seed is None else f"{route}_s{seed}")
            for route, family, mode, window in CANDIDATES[symbol]
            for seed in ([None] if family == "ridge" else range(3))]


def train(task, train_days, valid_days, folder, device="cpu", smoke=False, root=Path("."), shared=None):
    from .common.plan9_fit import fit
    if task not in tasks(task["symbol"], task["fold"]):
        raise ValueError("unregistered prediction task")
    train_days, valid_days = list(train_days), list(valid_days)
    check_dates(train_days, valid_days, smoke, task["fold"])
    if shared is not None:
        return fit(task, train_days, valid_days, Path(folder), device, smoke, Path(shared))
    with TemporaryDirectory(dir="/dev/shm" if Path("/dev/shm").exists() else None) as tmp:
        prepare(task["symbol"], train_days, valid_days, tmp, smoke, root)
        return fit(task, train_days, valid_days, Path(folder), device, smoke, Path(tmp))


def freeze(symbol, fold, models, folder):
    from .common.plan9_predict import freeze_candidates
    return freeze_candidates(symbol, fold, tasks(symbol, fold), models, folder)


def load(models, folder, device="cpu"):
    from .common.plan9_data import read
    from .common.plan9_predict import Predictor
    choice = read(Path(folder)/"selection.json")
    return Predictor(models, folder, tasks(choice["symbol"], choice["fold"]), device)


def predict_day(predictor, day, root=Path(".")):
    from .common.plan9_predict import predict_day as predict
    return predict(predictor, day, root)


def score_day(predictor, day, data, root=Path(".")):
    from .common.plan9_predict import score_day as score
    return score(predictor, day, data, root)
