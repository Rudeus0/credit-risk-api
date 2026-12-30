import json

from src.train import run_training

if __name__ == "__main__":
    meta = run_training()
    print(json.dumps(meta, indent=2))
