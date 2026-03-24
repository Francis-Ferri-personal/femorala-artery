import yaml
import os

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

if __name__ == "__main__":
    # Test loading
    cfg = load_config("config/baseline.yaml")
    print(cfg)
