import random
import pandas as pd
import os
import copy
import numpy as np
from common import *
from eval import Evaluator, EvalConfig
from config import *
import argparse
import datetime
import fire
from train_ranking import LocalRequest
from tqdm import tqdm

def calculate_consistency(predictions):
    if len(predictions) <= 1:
        return True
    first_pred = predictions[0]
    return all(check_consistency(pred, first_pred) for pred in predictions[1:])

def calculate_entropy(probs):
    prob_list = np.array(probs)
    entropy = - np.sum(prob_list) / len(prob_list)
    return entropy

def infer_and_split(
    task: str = 'mmlu',
    model: str = 'llama3.1',
    num_infer: int = 4,
    ranking_model_path: str = None,
    base_adapter: str = None,
):
    """
    Multi-inference for unlabeled data with batch ranking
    
    Args:
        task: Task name
        model: Model name
        num_infer: Number of inferences
        ranking_model_path: Path to the ranking model
        batch_size: Batch size for ranking predictions
        
    Returns:
        tuple: (clean_samples, noisy_samples) where each is a list of data dictionaries
    """
    print(f"=== Starting inference for task: {task} with model: {model} ===")
    
    # Load data and configs
    try:
        eval_config = TASK_CONFIG[task]
        unlabeled_df = pd.read_csv(eval_config['unlabeled_path'])
        all_data = prepare_data(unlabeled_df, eval_config)
    except Exception as e:
        print(f"Error loading data: {e}")
        return [], []

    # Configure model
    model_config = configure_model(model)
    
    # Multiple inference with progress bar
    all_predictions = run_multiple_inference(all_data, num_infer, model_config, eval_config, task, base_adapter)
    
    # Process results
    clean_samples, noisy_samples = process_predictions(
        all_data=all_data,
        all_predictions=all_predictions,
        check_fn=eval_config['check_fn'],
        ranking_model_path=ranking_model_path,
        model=model
    )
    
    # Save and report results
    save_and_report_results(
        clean_samples=clean_samples,
        noisy_samples=noisy_samples,
        save_dir=base_adapter,
    )

    return clean_samples, noisy_samples

def prepare_data(df: pd.DataFrame, config: dict) -> list:
    """Prepare data from DataFrame"""
    all_data = []
    for _, row in df.iterrows():
        d = row.to_dict()
        d['question_type'] = config['question_type'].lower()
        d['additional_prompt'] = config['additional_prompt']
        all_data.append(d)
    return all_data

def configure_model(model: str) -> dict:
    """Configure model settings"""
    if model in MODELS_CONFIG:
        config = MODELS_CONFIG[model]
        if 'url' in config:
            os.environ['LLM_BASE_URL'] = config['url']
        if 'OPENAI_API_KEY' in config:
            os.environ['OPENAI_API_KEY'] = config['OPENAI_API_KEY']
        return config
    return {
        'name': model
    }

def run_multiple_inference(all_data: list, num_infer: int, model_config: dict, eval_config: dict, task: str, base_adapter: str) -> list:
    """Run multiple inferences with progress tracking"""
    all_predictions = []
    
    for i in tqdm(range(num_infer), desc="Running inferences"):
        current_seed = int(datetime.datetime.now().timestamp() * 1000) + i
        random.seed(current_seed)
        
        print(f"Running inference {i+1} with seed {current_seed}")
        print(f"model_config: {model_config}")
        print(f"eval_config: {eval_config}")
        
        eval_instance = Evaluator(
            task=task,
            config=EvalConfig(
                model=model_config.get('name', ''),
                temperature=1.0,
                max_tokens=512,
                logprobs=True,
                lora_path=base_adapter,
                seed=current_seed
            ),
            samples=copy.deepcopy(all_data)
        )
        
        _ = eval_instance.run_inference(
            format_fn=format_question_vanilla,
            extract_fn=extract_result
        )
        all_predictions.append(eval_instance.samples)

        del eval_instance
        clear_mem()
    
    return all_predictions

def process_predictions(
    all_data: list,
    all_predictions: list,
    check_fn: callable,
    ranking_model_path: str = None,
    model: str = None,
) -> tuple:
    """Process predictions and split into clean and noisy samples"""
    clean_samples = []
    noisy_samples = []
    samples_to_rank = []

    # First pass: separate samples
    for i in range(len(all_data)):
        data_ = copy.deepcopy(all_data[i])
        avg_entropy = np.mean([calculate_entropy(pred[i]['logprobs']) for pred in all_predictions])
        sample_predictions = [pred[i]['Pred'] for pred in all_predictions]
        data_['predictions'] = sample_predictions
        
        is_consistent = calculate_consistency(sample_predictions)
        is_acc = check_fn(sample_predictions[0], data_['answer'])
        
        pseudo_label = extract_result(sample_predictions[0])

        if pseudo_label:
            if is_consistent:
                data_['PseudoLabel'] = pseudo_label
                data_['clean_flag'] = 1
                data_['is_acc'] = is_acc
                data_['entropy'] = avg_entropy
                clean_samples.append(data_)
            else:
                data_['clean_flag'] = 0
                data_['is_acc'] = is_acc
                data_['entropy'] = avg_entropy

                # use set() to remove duplicate predictions
                sample_predictions = list(set(sample_predictions))
                samples_to_rank.append((data_, sample_predictions))
                noisy_samples.append(data_)

    # Select Clean Samples with lowest 50% entropy
    entropy_values = [s['entropy'] for s in clean_samples]
    entropy_threshold = np.percentile(entropy_values, 30)
    clean_high_confid_samples = [s for s in clean_samples if s['entropy'] < entropy_threshold]


    total_samples = len(clean_samples) + len(noisy_samples)
    clean_accuracy = sum(s['is_acc'] for s in clean_samples) / len(clean_samples) if clean_samples else 0
    clean_high_confid_accuracy = sum(s['is_acc'] for s in clean_high_confid_samples) / len(clean_high_confid_samples) if clean_high_confid_samples else 0
    noisy_accuracy = sum(s['is_acc'] for s in noisy_samples) / len(noisy_samples) if noisy_samples else 0
    print(f'\n=== Multi-inference Results ===')
    print(f'Total Samples: {total_samples}')
    print(f'Clean Samples: {len(clean_samples)} ({len(clean_samples)/total_samples:.2%})')
    print(f'Clean Samples Accuracy: {clean_accuracy:.2%}')
    print(f'Clean High Confid Samples: {len(clean_high_confid_samples)} ({len(clean_high_confid_samples)/total_samples:.2%})')
    print(f'Clean High Confid Samples Accuracy: {clean_high_confid_accuracy:.2%}')
    print(f'Noisy Samples: {len(noisy_samples)} ({len(noisy_samples)/total_samples:.2%})')
    print(f'Noisy Samples Accuracy: {noisy_accuracy:.2%}')
    print(f'========================\n')

    noisy_samples = []

    # Process all ranking samples at once
    if ranking_model_path and samples_to_rank:
        print(f"Ranking {len(samples_to_rank)} samples...")
        questions = [data[0]['question'] for data in samples_to_rank]
        predictions_list = [data[1] for data in samples_to_rank]
        
        ranker = LocalRequest(model_path=model, lora_path=ranking_model_path)
        
        # Prepare all pairwise comparisons
        all_messages = []
        comparison_info = []  # [(sample_idx, pred_idx_i, pred_idx_j), ...]
        
        for q_idx, (question, predictions) in enumerate(zip(questions, predictions_list)):
            for i in range(len(predictions)):
                for j in range(i + 1, len(predictions)):
                    ranking_data = {
                        'question': question,
                        'response_1': predictions[i],
                        'response_2': predictions[j]
                    }
                    prompt = format_rank_question(ranking_data)
                    all_messages.append([{"role": "user", "content": prompt}])
                    comparison_info.append((q_idx, i, j))

        # Get all comparison results
        if all_messages:
            try:
                all_results = ranker.batch_req(
                    messages_list=all_messages,
                    config={
                        "temperature": 0.1,
                        "max_tokens": 10,
                        "logprobs": True
                    }
                )

                # Process results for each sample
                for (q_idx, i, j), result in zip(comparison_info, all_results):
                    data_ = samples_to_rank[q_idx][0]
                    predictions = samples_to_rank[q_idx][1]
                    
                    response = result['response'].lower()
                    logprobs = result.get('logprobs', [])
                    confidence = np.exp(logprobs[0]) if logprobs else (0.9 if 'y' in response or 'n' in response else 0.6)
                    
                    # Create noisy sample with ranking results
                    noisy_sample = data_.copy()
                    if 'y' in response or '1' in response:
                        noisy_sample['chosen'] = predictions[i]
                        noisy_sample['rejected'] = predictions[j]
                    else:
                        noisy_sample['chosen'] = predictions[j]
                        noisy_sample['rejected'] = predictions[i]
                    noisy_sample['ranking_confidence'] = confidence
                    noisy_samples.append(noisy_sample)

            except Exception as e:
                print(f"Error during batch ranking: {e}")
                # Fallback: use first prediction as chosen and second as rejected
                for data_, predictions in samples_to_rank:
                    noisy_sample = data_.copy()
                    noisy_sample['chosen'] = predictions[0]
                    noisy_sample['rejected'] = predictions[1]
                    noisy_sample['ranking_confidence'] = 0.5
                    noisy_samples.append(noisy_sample)

    return clean_high_confid_samples, noisy_samples

def save_and_report_results(clean_samples: list, noisy_samples: list, save_dir: str):
    """Save results and print summary"""
    os.makedirs(save_dir, exist_ok=True)
    pd.DataFrame(clean_samples).to_csv(f'{save_dir}/clean.csv', index=False)
    pd.DataFrame(noisy_samples).to_csv(f'{save_dir}/noisy.csv', index=False)


if __name__ == "__main__":
    fire.Fire(infer_and_split)
