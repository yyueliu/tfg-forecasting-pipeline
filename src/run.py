from src.utils.config import load_config
from src.utils.reproducibility import set_global_seed

def main():
    cfg = load_config()
    set_global_seed(cfg["project"]["seed"])

if __name__ == "__main__":
    main()