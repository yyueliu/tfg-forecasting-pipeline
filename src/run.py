from src.data.preprocess import main as preprocess_main
from src.run_models import main as models_main
from src.run_visualization import main as viz_main

def main():

    print("=== Step 1: Preprocess ===")
    preprocess_main()

    print("=== Step 2: Train and evaluate ===")
    models_main()

    print("=== Step 3: Visualize ===")
    viz_main()

if __name__ == "__main__":
    main()