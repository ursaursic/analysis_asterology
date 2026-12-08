import pandas as pd
import os
from tqdm import tqdm  # For displaying progress bars during iteration
import yaml  # For reading YAML configuration files
import argparse  # For parsing command-line arguments

from utils import *  # Assuming utility functions like plot_trajectories and plot_displacement are in this module


def main(config_path):
    """
    Only run if you want to plot trajectories and displacements. 
    Process files, generate plots, and save them based on a configuration file.
    
    Args:
        config_path (str): Path to the YAML configuration file.
    """
    
    # Load configuration file
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    
    # Define necessary directories based on the configuration
    dir_plots = os.path.join(config['dir_parent'], '3_output')
    dir_analysis = os.path.join(config['dir_parent'], '1_analysis')
    dir_measurements_extended = os.path.join(dir_analysis, 'measurements_extended_info')
    subtract_background = config['subtract_background'] 
    subtr_bck_label = 'subtr_bck' if subtract_background else 'no_subtr_bck'
    df_general_info = load_measurements_info(config['filepath_measurements_info'])
    

    # Iterate through all files in the 'measurements_extended_info' directory
    for (idx, filename) in enumerate(df_general_info['trackmate_file'].apply(lambda x: os.path.basename(x).split('.')[0])):
        filepath = os.path.join(dir_measurements_extended, f'{filename}_extended.h5')

        magnet_info = get_magnet_info(df_general_info, idx)  # first_pulse and period can be non-integer frames
        dt = df_general_info['time_interval (s)'].values[idx]
        
        # Read HDF5 file and retrieve the data and metadata
        df = pd.read_hdf(filepath, key='df')  # Load the dataframe
        with pd.HDFStore(filepath, mode='r') as store:
            comments = store.get_storer('df').attrs.metadata  # Retrieve metadata

        print(df['CORRECTED DISPLACEMENT [um]'])

        # Create directories for storing plots if they don't already exist
        os.makedirs(os.path.join(dir_plots, 'trajectories'), exist_ok=True)
        os.makedirs(os.path.join(dir_plots, 'displacement'), exist_ok=True)

        if "DO NOT USE" in comments:
            print(f"Skipping {filename} due to 'DO NOT USE' comment.")
            continue
        
        for track_id in tqdm(df['TRACK_ID'].unique()):
            df_track = df[df['TRACK_ID'] == track_id]
            # Save plots as PNG files in the appropriate directories
            plot_trajectories(filename, df_track, comments, dt, magnet_info, save_to_filepath=os.path.join(dir_plots, 'trajectories', f'{filename}_{track_id}_{subtr_bck_label}.png'))
            plot_displacement(filename, df_track, comments, dt, magnet_info, save_to_filepath=os.path.join(dir_plots, 'displacement', f'{filename}_{track_id}_{subtr_bck_label}.png'))


if __name__ == "__main__":
    # Argument parser for command-line execution
    parser = argparse.ArgumentParser(description='Process some parameters.')
    parser.add_argument('config', type=str, help='Path to the configuration file')
    
    # Parse the arguments and execute the main function
    args = parser.parse_args()
    main(args.config)
    print("All done! :)")
