"""Train a synthetic reference classifier; not for production use."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Path for the new model artifact")
    args = parser.parse_args()

    data = pd.read_csv(Path(__file__).with_name("train.csv"))
    model = LogisticRegression(solver="liblinear", random_state=0)
    model.fit(data[["feature_a", "feature_b"]], data["label"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as artifact:
        joblib.dump(model, artifact)
    print(f"Reference model written to {output}")


if __name__ == "__main__":
    main()
