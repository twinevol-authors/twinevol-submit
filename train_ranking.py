import pandas as pd
import os
import sys
sys.path.append('..')
from common import *
from config import *
from eval import Evaluator, EvalConfig
from trainer.sft import SFTTrain
import fire
import json
import ast
import numpy as np
from utils.localreq import LocalRequest
import yaml
import subprocess
from pathlib import Path
from datetime import datetime


def generate_ranking_data(eval_results):
    """Generate ranking data for SFT training.
    
    Args:
        eval_results: List of evaluation results containing predictions and ground truth
        
    Returns:
        List of dictionaries with question, chosen response and rejected response
    """
    ranking_data = []
    for sample in eval_results:
        if 'Pred' not in sample or 'answer' not in sample:
            continue
            
        # Format the ground truth answer
        gt_answer = pack_answer(sample)
        pred_answer = f"Answer: {sample['Pred']}"
        
        # Only include samples where prediction differs from ground truth
        if gt_answer.lower() != pred_answer.lower():
            # Create ranking sample with full context
            ranking_sample = {
                'question': sample['question'],
                'options': sample.get('options', []),
                'response_1': gt_answer,
                'response_2': pred_answer,
                'chosen': gt_answer,
                'rejected': pred_answer
            }
            ranking_data.append(ranking_sample)
    
    return ranking_data

# 添加从convert_data.py中复制的辅助函数
def parse_string(s):
    s = s.replace("array(", "").replace(", dtype=object)", "")
    return ast.literal_eval(s)

def clean_string(pl):
    if "' '" in pl or '" "' in pl:
        pl = pl.strip('[]').split("' '")
        pl = [item.strip("' ") for item in pl]
    if isinstance(pl, str) and pl.startswith('['):
        pl = parse_string(pl)
    if isinstance(pl, list):
        pl = get_the_shortest_str_inlist(pl)
    pl = pl.replace('"', '').replace("'", '').replace('[]', '')
    pl = pl.rstrip('. ').strip()
    return pl

def generate_sft_conversations(eval_results):
    """Generate conversation data for SFT training in Alpaca format.
    
    Args:
        eval_results: List of evaluation results containing predictions and ground truth
        
    Returns:
        List of conversations in Alpaca format for SFT trainer
    """
    conversations = []
    for sample in eval_results:
        if 'Pred' not in sample or 'answer' not in sample:
            continue
            
        # Format the ground truth and predicted answers
        gt_answer = pack_answer(sample)
        pred_answer = f"Answer: {sample['Pred']}"
        
        # Only include samples where prediction differs from ground truth
        if gt_answer.lower() != pred_answer.lower():
            # Create ranking data for both orders
            ranking_data_1 = {
                'question': sample['question'],
                'options': sample.get('options', []),
                'response_1': gt_answer,    # Ground truth first
                'response_2': pred_answer
            }
            
            ranking_data_2 = {
                'question': sample['question'],
                'options': sample.get('options', []),
                'response_1': pred_answer,   # Prediction first
                'response_2': gt_answer
            }
            
            # Add positive sample (ground truth is better)
            conversations.append({
                "instruction": format_rank_question(ranking_data_1),
                "input": "",
                "output": "Answer: Y"  # First response (ground truth) is better
            })
            
            # Add negative sample (prediction is worse)
            conversations.append({
                "instruction": format_rank_question(ranking_data_2),
                "input": "",
                "output": "Answer: N"  # First response (prediction) is worse
            })
    
    return conversations

def process_comparison_results(predictions: list, pairs: list, results: list) -> tuple[list, list]:
    """Process comparison results for a single question"""
    scores = [0.0] * len(predictions)
    pred_confidences = [0.0] * len(predictions)
    
    for (i, j), result in zip(pairs, results):
        response = result['response'].lower()
        logprobs = result.get('logprobs', [])
        
        # Calculate confidence
        confidence = np.exp(logprobs[0]) if logprobs else (0.9 if 'y' in response or 'n' in response else 0.6)
        
        # Update scores
        if 'y' in response or '1' in response:
            scores[i] += confidence
            pred_confidences[i] = max(pred_confidences[i], confidence)
        else:
            scores[j] += confidence
            pred_confidences[j] = max(pred_confidences[j], confidence)
    
    return scores, pred_confidences

def train_ranking_model(
    model_name: str,
    task: str = 'arc',
    adapter: str = None,
    base_adapter: str = None,
    train: bool = True
):
    """Generate preference data from LLM responses and optionally train SFT model.
    
    Args:
        model_name (str): Base model name or path
        task (str): Task name
        adapter (str): Output path for adapter weights
        base_adapter (str): Path to base adapter weights for continued training
        train (bool): Whether to train SFT model
    """
    model_nickname = model_name.split('/')[-1]
    task_config = TASK_CONFIG[task]
    
    # Initialize evaluation config
    eval_config = EvalConfig(
        model=model_name,
        lora_path=base_adapter,
        temperature=1,
        max_tokens=1024,
        logprobs=True
    )
    
    # Load test samples
    test_df = pd.read_csv(task_config['labeled_path'])
    test_samples = []
    for _, row in test_df.iterrows():
        d = row.to_dict()
        d['question_type'] = task_config['question_type']
        d['additional_prompt'] = task_config['additional_prompt']
        test_samples.append(d)

    # Initialize evaluator
    evaluator = Evaluator(
        task=task,
        config=eval_config,
        samples=test_samples
    )
    
    # Run inference
    accuracy = evaluator.run_inference(
        format_fn=format_question_vanilla,
        extract_fn=extract_result
    )

    # print accuracy
    print(f"Accuracy: {accuracy}")
    
    # Get results and generate conversations
    results = evaluator.samples  # Now using samples from evaluator
    conversations = generate_sft_conversations(results)
    
    # Setup output paths
    timestamp = datetime.now().strftime("%d%H%M%S")
    output_dir = f"save/{model_nickname}/{task}/ranking" if not adapter else adapter
    os.makedirs(output_dir, exist_ok=True)
    
    dataset_name = f'{task}_ranking_{timestamp}'
    dataset_path = f"{output_dir}/{dataset_name}.json"
    dataset_absolute_path = str(Path(dataset_path).absolute())
    
    # Save conversations
    save_dataset(conversations, dataset_path)
    
    # Update dataset info
    dataset_info_path = 'data/dataset_info.json'
    with open(dataset_info_path, 'r') as f:
        dataset_info = json.load(f)
    dataset_info[dataset_name] = {
        "file_name": dataset_absolute_path,
    }
    with open(dataset_info_path, 'w') as f:
        json.dump(dataset_info, f, indent=2)
    
    if train:
        # Create training config
        config_path = create_yaml_config(model_name, dataset_name, output_dir, base_adapter)
        
        print(f'Starting SFT training with {len(conversations)} conversations...')
        print(f'Config path: {config_path}')
        print(f'Adapter weights will be saved to: {output_dir}')
        
        # Train using LlamaFactory CLI
        cmd = ["llamafactory-cli", "train", config_path]
        print(f"Running command: {' '.join(cmd)}")
        subprocess.run(cmd)

def save_dataset(conversations: list, output_path: str):
    """Save conversations to JSON file"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(conversations, f, indent=2)
    print(f"Saved {len(conversations)} examples to {output_path}")

def create_yaml_config(model: str, dataset_name: str, output_dir: str, base_adapter: str = None) -> str:
    """Create training config from template"""
    # Load template
    with open('config/sft.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Update config
    config['model_name_or_path'] = model
    config['dataset'] = f'{dataset_name}'
    config['output_dir'] = output_dir
    if base_adapter:
        config['adapter_name_or_path'] = base_adapter

    # Save updated config
    config_path = f'{output_dir}/sft.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    
    return config_path

# Update exports
__all__ = ['train_ranking_model', 'LocalRequest']

if __name__ == "__main__":
    fire.Fire(train_ranking_model)
