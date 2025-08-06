import pandas as pd
import json
from common import *
from config import *
import os


def format_question_alpaca(row, format_fn=format_question_vanilla):
    row = row.to_dict()
    row['question_type'] = eval_config['question_type']
    row['additional_prompt'] = eval_config['additional_prompt']
    input_text = format_fn(row)
    output_test = pack_answer(row)
    return {
        "instruction": input_text,
        "input": '',
        "output": output_test
    }


if __name__ == '__main__':
    # task = 'drop'
    # task_list = ['mmlu', 'mmlu_pro', 'pubmedqa', 'usmle', 'fpb', 'arc', 'convfinqa','drop', 'gsm8k']
    task_list = ['arc']
    model='llama3.1'
    output_format = 'alpaca'
    root_data_dir = 'data'

    for task in task_list:
        datatype = f'labeled'
        input_file = f'{root_data_dir}/{task}/{datatype}.csv'
        if not os.path.exists(input_file):
            continue
        print(f'Processing {input_file}')
        output_path = f'data-{output_format}/{task}/{datatype}.json'
        output_root_path = f'{root_data_dir}/{output_path}'
        os.makedirs(os.path.dirname(output_root_path), exist_ok=True)
        eval_config = TASK_CONFIG[task]
        format_fn=format_question_vanilla
        check_fn=eval_config['check_fn']
        extract_fn=extract_result
        df = pd.read_csv(input_file)

        # pl_consistency = (df['PseudoLabel'] == df['potential_answer']).mean()
        # print(f'PseudoLabel consistency: {pl_consistency}')

        examples = [format_question_alpaca(row, format_fn) for _, row in df.iterrows()]

        with open(output_root_path, 'w') as f:
            json.dump(examples, f, indent=2)
        
        # read and write into ./data/dataset_info.json
        with open('./data/dataset_info.json', 'r') as f:
            dataset_info = json.load(f)
        dataset_info[f'{task}-{model}-{datatype}'] = {
            "file_name": output_path
        }
        with open('./data/dataset_info.json', 'w') as f:
            json.dump(dataset_info, f, indent=2)

        print(f'Finished formatting {len(examples)} examples to {output_root_path}')