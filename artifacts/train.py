
import argparse
import os
import glob
import pandas as pd
import xgboost as xgb
import numpy as np

feature_cols = [
    "geo_0", "geo_1", "geo_2", "geo_3", "geo_4",
    "has_geo4", "rule_impulse", "rule_bearish_impulse",
    "fib_dist_0", "fib_dist_1", "fib_dist_2", "fib_dist_3", "fib_dist_4",
    "fib_nearest_0", "fib_nearest_1", "fib_nearest_2", "fib_nearest_3", "fib_nearest_4",
    "W3_vs_W5"
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--test", type=str, default=os.environ.get("SM_CHANNEL_TEST"))

    # Hyperparameters
    parser.add_argument("--n_estimators", type=int, default=1950)
    parser.add_argument("--max_depth", type=int, default=12)
    parser.add_argument("--learning_rate", type=float, default=0.02610657559484301)
    parser.add_argument("--subsample", type=float, default=0.6634777682293842)
    parser.add_argument("--colsample_bytree", type=float, default=0.9938251502689213)
    parser.add_argument("--colsample_bylevel", type=float, default=0.9370534392223946)
    parser.add_argument("--colsample_bynode", type=float, default=0.6898038824433784)
    parser.add_argument("--min_child_weight", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=2.1885764833430654)
    parser.add_argument("--reg_alpha", type=float, default=0.008033110284608319)
    parser.add_argument("--reg_lambda", type=float, default=0.00013478683203595987)
    parser.add_argument("--max_delta_step", type=float, default=6.77593421717851)
    parser.add_argument("--grow_policy", type=str, default="depthwise")
    args = parser.parse_args()

    # ── Load & train ──────────────────────────────────────────────
    print("Loading train data...")
    train_files = glob.glob(os.path.join(args.train, "train.parquet", "part-*.parquet"))
    train_df = pd.concat([pd.read_parquet(f) for f in train_files], ignore_index=True)
    X_train = train_df[feature_cols].astype(float)
    y_train = train_df["label"]
    print(f"Train size: {len(train_df):,}")

    best_params = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "subsample": args.subsample,
        "colsample_bytree": args.colsample_bytree,
        "colsample_bylevel": args.colsample_bylevel,
        "colsample_bynode": args.colsample_bynode,
        "min_child_weight": args.min_child_weight,
        "gamma": args.gamma,
        "reg_alpha": args.reg_alpha,
        "reg_lambda": args.reg_lambda,
        "max_delta_step": args.max_delta_step,
        "grow_policy": args.grow_policy,
        "tree_method": "hist",
        "device": "cpu",
        "eval_metric": "logloss",
        "random_state": 42,
        "n_jobs": -1,
    }

    print(f"Hyperparameters: {best_params}")
    print("Training...")
    model = xgb.XGBClassifier(**best_params)
    model.fit(X_train, y_train)

    model_path = os.path.join(args.model_dir, "xgb_best_model.json")
    model.save_model(model_path)
    print(f"Model saved to {model_path}")

    # ── Inference on test set ─────────────────────────────────────
    print("Loading test data...")
    test_files = glob.glob(os.path.join(args.test, "test.parquet", "part-*.parquet"))
    test_df = pd.concat([pd.read_parquet(f) for f in test_files], ignore_index=True)
    X_test = test_df[feature_cols].astype(float)
    print(f"Test size: {len(test_df):,}")

    print("Running predictions...")
    preds_proba = model.predict_proba(X_test)[:, 1]
    preds_label = model.predict(X_test)

    test_df["pred_label"] = preds_label
    test_df["pred_proba"] = preds_proba

    preds_path = os.path.join(args.model_dir, "test_predictions.csv")
    test_df[["pred_label", "pred_proba"]].to_csv(preds_path, index=False)
    print(f"Predictions saved to {preds_path}")

    print(f"Predicted class distribution:\\n{pd.Series(preds_label).value_counts().to_string()}")
    if "label" in test_df.columns:
        from sklearn.metrics import roc_auc_score, classification_report
        auc = roc_auc_score(test_df["label"], preds_proba)
        print(f"Test AUC: {auc:.5f}")
        print(classification_report(test_df["label"], preds_label))
