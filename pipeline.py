import os
import fire
from train_sft import train_sft
from infer_rank import infer_and_split
from train_simpo import train_simpo
from train_ranking import train_ranking_model
from config import TASK_CONFIG, MODELS_CONFIG
from eval import eval_model
import pickle
from common import *
import datetime

def run_pipeline(
    task: str = "mmlu",
    model: str = "llama3.1",
    num_infer: int = 4,
    base_model_path: str = None,
    output_dir: str = None
):
    """
    Run the complete TwinEvol pipeline
    
    Args:
        task: Task name (e.g. 'mmlu', 'arc')
        model: Model name from config
        num_infer: Number of inference iterations
        base_model_path: Path to base model (optional)
        output_dir: Output directory (optional)
    """
    
    if task not in TASK_CONFIG:
        raise ValueError(f"Task {task} not found in config")
        
    if model not in MODELS_CONFIG:
        raise ValueError(f"Model {model} not found in config")
    
    # Set default paths
    if not output_dir:
        timestamp = datetime.datetime.now().strftime("%m%d_%H")
        output_dir = f"save/{model}/{task}_{timestamp}"
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Use base_model_path if provided
    model_path = base_model_path if base_model_path else MODELS_CONFIG[model]['name']
    
    # Step 1: Train SFT model on labeled data
    print("\n=== Step 1: Training SFT Model ===")
    sft_output_dir = os.path.join(output_dir, "sft")
    labeled_path = TASK_CONFIG[task].get('labeled_path')
    labeled_data_samples = load_dataset(labeled_path, TASK_CONFIG[task])
    # if exists, skip
    train_sft(
        dataset=task,
        model=model_path,
        adapter=sft_output_dir,
        samples_list=[labeled_data_samples]
    )

    print("\nEvaluating SFT Model:")
    eval_model(
        task=task,
        model=model_path,
        adapter=sft_output_dir
    )

    for iteration in range(4):
        print(f"\n=== Iteration {iteration + 1} ===")

        # Use previous iteration's SimPO model as base_adapter if available
        current_base_adapter = sft_output_dir
        if iteration > 0:
            prev_simpo_dir = os.path.join(output_dir, f"iter_{iteration-1}", "simpo")
            if os.path.exists(prev_simpo_dir):
                current_base_adapter = prev_simpo_dir


        # Step 2: Train ranking model
        print("\n=== Step 2: Training Ranking Model ===")
        ranking_output_dir = os.path.join(output_dir, f"ranking_{iteration}")
        # ranking_output_dir = os.path.join("save/llama3.1/mmlu/ranking")
        if os.path.exists(ranking_output_dir):
            print(f"Ranking model already exists in {ranking_output_dir}, skipping...")
        else:
            train_ranking_model(
                model_name=model_path,  # Use the model_path here
                adapter=ranking_output_dir,
                base_adapter=current_base_adapter,
                task=task,
                train=True
            )
        
        # Step 3: Run inference and ranking to split data
        print("\n=== Step 3: Running Inference and Ranking ===")
        
        # Create iteration-specific directories
        iter_dir = os.path.join(output_dir, f"iter_{iteration}")
        samples_dir = os.path.join(iter_dir, "samples")
        clean_samples_path = os.path.join(samples_dir, "clean_samples.pkl")
        noisy_samples_path = os.path.join(samples_dir, "noisy_samples.pkl")
        
        
        clean_samples, noisy_samples = infer_and_split(
            task=task,
            model=model_path,
            num_infer=num_infer,
            ranking_model_path=ranking_output_dir,
            base_adapter=current_base_adapter
        )
        
        # Save samples for future use
        os.makedirs(samples_dir, exist_ok=True)
        with open(clean_samples_path, "wb") as f:
            pickle.dump(clean_samples, f)
        with open(noisy_samples_path, "wb") as f:
            pickle.dump(noisy_samples, f)
        print(f"Samples saved to {samples_dir}")
        
        # Step 4: Train clean SFT model
        print("\n=== Step 4: Training Clean SFT Model ===")
        clean_sft_output_dir = os.path.join(iter_dir, "clean-sft")
        
        train_sft(
            dataset=task,
            model=model_path,
            adapter=clean_sft_output_dir,
            base_adapter=current_base_adapter,
            samples_list=[clean_samples],
            config_name="sft-ft"
        )

        print("\nEvaluating Clean SFT Model:")
        eval_model(
            task=task,
            model=model_path,
            adapter=clean_sft_output_dir
        )
        
        print("\n=== Step 5: Training SimPO Model ===")
        simpo_output_dir = os.path.join(iter_dir, "simpo")
        
        train_simpo(
            dataset=task,
            model=model_path,
            adapter=simpo_output_dir,
            base_adapter=clean_sft_output_dir,
            samples=noisy_samples
        )

        print(f"\nEvaluating SimPO Model (Iteration {iteration + 1}):")
        eval_model(
            task=task,
            model=model_path,
            adapter=simpo_output_dir
        )

if __name__ == "__main__":
    fire.Fire(run_pipeline)

