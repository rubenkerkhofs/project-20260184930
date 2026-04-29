import papermill as pm
import pandas as pd

import os
from tqdm import tqdm

# Run the notebook with the specified parameters
seeds = pd.read_parquet('analyses/random_seeds.parquet')['0'].tolist()


experiment_name = 'rcp85_25_inventory_low_protection_highest_exposure_200'
for seed in tqdm(seeds[:100], desc="Processing seeds"):
    if os.path.exists(f'analyses/asset_results/{experiment_name}/{seed}.parquet'):
        continue
    try:
        pm.execute_notebook(
            'analyses/template.ipynb',
            f'analyses/template_output_high_inv_high_prot.ipynb',
            parameters={
                'seed': seed,
                'flood_protection': 5,
                'time_horizon': 10,
                'experiment_name': experiment_name,
                'rcp_scenario': 'rcp85', # present, rcp26, rcp85
                'adaptation': 'highest_exposure',
                'number_to_adapt':50
            }
        )
    except:
        print(f"Error processing seed {seed}, skipping...")
        continue

experiment_name = 'rcp85_25_inventory_low_protection_highest_exposure_250'
for seed in tqdm(seeds[:100], desc="Processing seeds"):
    if os.path.exists(f'analyses/asset_results/{experiment_name}/{seed}.parquet'):
        continue
    try:
        pm.execute_notebook(
            'analyses/template.ipynb',
            f'analyses/template_output_high_inv_high_prot.ipynb',
            parameters={
                'seed': seed,
                'flood_protection': 5,
                'time_horizon': 10,
                'experiment_name': experiment_name,
                'rcp_scenario': 'rcp85', # present, rcp26, rcp85
                'adaptation': 'highest_exposure',
                'number_to_adapt': 100
            }
        )
    except:
        print(f"Error processing seed {seed}, skipping...")
        continue
