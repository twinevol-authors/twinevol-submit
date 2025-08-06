import pandas as pd
import json
import random
import fire
import yaml
import os
import subprocess
from pathlib import Path
from datetime import datetime
from common import *
from config import TASK_CONFIG, MODELS_CONFIG


def load_dataset(data_path: str, task_config: dict) -> list:
    """Load and convert dataset to DPO format matching LLaMA-Factory's format"""
    conversations = []
    
    if data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
        for _, row in df.iterrows():
            # Get base question and answer
            question = row['question']
            options = row['options']
            correct_answer = row['answer']
            
            # Create a new row dict for formatting
            format_row = {
                'question': question,
                'answer': correct_answer,
                'options': options,
                'question_type': task_config['question_type'],
                'additional_prompt': task_config['additional_prompt']
            }
            
            candidates = ['A', 'B', 'C', 'D']
            if correct_answer not in candidates:
                continue
            
            candidates.remove(correct_answer)
            wrong_answer = random.choice(candidates)
            
            # Format chosen and rejected responses
            chosen_row = format_row.copy()
            rejected_row = format_row.copy()
            chosen_row['answer'] = correct_answer
            rejected_row['answer'] = wrong_answer
            
            # Convert to DPO format
            conversations.append({
                "conversations": [
                    {
                        "from": "human",
                        "value": format_question_vanilla(chosen_row)
                    }
                ],
                "chosen": {
                    "from": "gpt",
                    "value": pack_answer(chosen_row)
                },
                "rejected": {
                    "from": "gpt",
                    "value": pack_answer(rejected_row)
                }
            })
            
    else:
        raise ValueError("Unsupported file format. Please use .csv")
    
    return conversations

def save_dataset(conversations: list, output_path: str):
    """Save conversations to JSON file"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(conversations, f, indent=2)
    print(f"Saved {len(conversations)} examples to {output_path}")

def create_yaml_config(model: str, dataset_name: str, output_dir: str, base_adapter: str = None) -> str:
    """Create training config from template"""
    # Load template
    with open('config/simpo.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Update config
    config['model_name_or_path'] = model
    config['dataset'] = dataset_name
    config['output_dir'] = output_dir
    if base_adapter:
        config['adapter_name_or_path'] = base_adapter

    # Save updated config
    config_path = f'{output_dir}/simpo.yaml'
    os.makedirs(output_dir, exist_ok=True)
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    
    return config_path

def process_samples(samples: list, task_config: dict) -> list:
    """Process samples list into DPO format matching LLaMA-Factory's format"""
    conversations = []
    
    for sample in samples:
        # For noisy samples from infer_rank, use chosen/rejected responses
        if 'chosen' in sample and 'rejected' in sample:
            format_row = {
                'question': sample['question'],
                'options': sample.get('options', ''),
                'question_type': task_config['question_type'],
                'additional_prompt': task_config['additional_prompt']
            }
            conversations.append({
                "conversations": [
                    {
                        "from": "human",
                        "value": format_question_vanilla(format_row)
                    }
                ],
                "chosen": {
                    "from": "gpt",
                    "value": sample['chosen']
                },
                "rejected": {
                    "from": "gpt", 
                    "value": sample['rejected']
                }
            })
            # continue

    return conversations

def train_simpo(dataset: str, model: str = None, adapter: str = None, base_adapter: str = None, samples: list = None):
    """
    Train SimPO model using LLaMA-Factory
    
    Args:
        dataset: Dataset name from config
        model: Model path or name
        adapter: Output adapter path
        base_adapter: Base adapter path to start from
        samples: Optional list of samples (e.g. noisy samples from infer_rank)
    """
    if dataset not in TASK_CONFIG:
        raise ValueError(f"Dataset {dataset} not found in config")
    task_config = TASK_CONFIG[dataset]

    # Step 1 & 2: Load and convert dataset
    if not samples:
        labeled_path = task_config.get('labeled_path')
        if not labeled_path:
            raise ValueError(f"No labeled_path found for dataset {dataset}")
        conversations = load_dataset(labeled_path, task_config)
    else:
        conversations = process_samples(samples, task_config)

    # Save converted dataset
    model_nickname = model.split('/')[-1]
    timestamp = datetime.now().strftime("%d%H%M%S")
    output_dir = f"save/{model_nickname}/{dataset}/simpo" if not adapter else adapter
    
    dataset_name = f'{dataset}_simpo_{timestamp}'
    dataset_path = f"{output_dir}/{dataset_name}.json"
    dataset_absolute_path = str(Path(dataset_path).absolute())

    config_path = create_yaml_config(model, dataset_name, output_dir, base_adapter)
    save_dataset(conversations, dataset_path)

    # Update dataset info
    dataset_info_path = 'data/dataset_info.json'
    with open(dataset_info_path, 'r') as f:
        dataset_info = json.load(f)
    dataset_info[dataset_name] = {
        "file_name": dataset_absolute_path,
        "ranking": True,
        "formatting": "sharegpt",
        "columns": {
            "messages": "conversations",
            "chosen": "chosen",
            "rejected": "rejected"
        }
    }
    with open(dataset_info_path, 'w') as f:
        json.dump(dataset_info, f, indent=2)

    # Train using LLaMA-Factory CLI
    cmd = ["llamafactory-cli", "train", config_path]
    
    print(f"Running command: {' '.join(cmd)}")
    subprocess.run(cmd)

if __name__ == "__main__":
    fire.Fire(train_simpo)
