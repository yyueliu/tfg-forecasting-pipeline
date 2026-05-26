from src.data.preprocess import main as preprocess_main
from src.run_models import main as models_main
from src.run_visualization import main as viz_main

def main(config_path: str = "config/config.yaml", models=None):

    print("=== Step 1: Preprocess ===")
    preprocess_main(config_path)

    print("=== Step 2: Train and evaluate ===")
    models_main(config_path, models=models)

    print("=== Step 3: Visualize ===")
    viz_main(config_path)

if __name__ == "__main__":
    main()