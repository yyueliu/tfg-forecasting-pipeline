from src.data.preprocess import main as preprocess_main
from src.run_models import main as models_main
from src.run_visualization import main as viz_main
from src.utils.config import load_config
from src.utils.reproducibility import set_global_seed

def main():
    cfg = load_config()
    set_global_seed(cfg["project"]["seed"])

    print("=== Step 1: Preprocess ===")
    preprocess_main()

    print("=== Step 2: Train and evaluate ===")
    models_main()

    print("=== Step 3: Visualize ===")
    viz_main()

if __name__ == "__main__":
    main()