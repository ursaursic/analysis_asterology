
import pandas as pd
import os

import matplotlib.pyplot as plt
import seaborn as sns
import h5py
from tqdm import tqdm  # For displaying progress bars during iteration
import yaml  # For reading YAML configuration files
import argparse  # For parsing command-line arguments

from colors_TUD import *
from utils import *


def main(config_path):
    # Load configuration from YAML file
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    dir_plots = os.path.join(config['dir_parent'], '3_output')  # Folder for saving plots
    dir_analysis = os.path.join(config['dir_parent'], '1_analysis')  # Folder for saving analysis results 
    force_ranges = config['force_ranges']  # Force ranges for averaging curves
    subtract_backgroung = config['subtract_background']  # Whether to subtract background from displacement

    displacement_column = 'CORRECTED DISPLACEMENT [um]' if subtract_backgroung else 'DISPLACEMENT [um]'  # Use the original displacement, not corrected
    subtr_bck_label = 'subtr_bck' if subtract_backgroung else 'no_subtr_bck'

    df_all_tracks = pd.read_csv(dir_plots + f'/results/all_full_tracks_{subtr_bck_label}.csv')
    df_general_info = pd.read_csv(config['filepath_measurements_info'], delimiter=';', encoding='utf-8')

    for (i, filepath) in enumerate(df_general_info['trackmate_file'].values):
        condition = df_general_info['condition'].values[i]
        m_phase  = [df_general_info['M-phase start'].values[i], df_general_info['M-phase end'].values[i]]

        # load properties data
        df_results_all = pd.read_csv(dir_plots + f'/results/results_material_properties_{subtr_bck_label}.csv')
        df_results_all.sort_values(by=['TRACK_ID'], ascending=False, inplace=True)

        df_results_filtered = filter_data_recovery(df_results_all)

        df_all_tracks['USABLE'] = 0
        for filename in df_all_tracks['file'].unique():
            df_file = df_all_tracks[df_all_tracks['file']==filename]
            for track_id in df_file['TRACK_ID'].unique():
                df_track = df_file[df_file['TRACK_ID']==track_id]
                for pulse_n in df_track['PULSE_NUMBER'].unique():
                    if len(df_results_filtered.loc[(df_results_filtered['file']==filename)&(df_results_filtered['TRACK_ID']==track_id)&(df_results_filtered['PULSE_NUMBER']==pulse_n), 'relative_dif'].values)>0:
                        df_all_tracks.loc[(df_all_tracks['file']==filename)&(df_all_tracks['TRACK_ID']==track_id)&(df_all_tracks['PULSE_NUMBER']==pulse_n), 'USABLE']=1

        print(f'After filtering based on relative recovery we are left with {100*len(df_results_filtered)/len(df_results_all)}% of the data for calculated parameters.')

        df_all_tracks = df_all_tracks.sort_values(by=['TRACK_ID', 'NORMALIZED_TIME'], ascending=True)
        df_all_tracks.to_csv(dir_plots + f'/results/all_full_tracks_{subtr_bck_label}.csv', index=False)

        df_results_from_averaged_tracks = pd.DataFrame(columns=['NORMALIZED_TIME', displacement_column,'MAGNET_STATUS',  'AVG_FORCE', 'COUNT'])

        # All averaged tracks 
        for force_range in tqdm(force_ranges):

            df_force_range = df_all_tracks[(df_all_tracks['AVG_FORCE']>=force_range[0])&(df_all_tracks['AVG_FORCE']<force_range[1])&(df_all_tracks['USABLE']==1)&(df_all_tracks['FRAME']<m_phase[0])]

            df_data_filtered = df_force_range
            df_grouped_mean = df_data_filtered.groupby(by=['file', 'NORMALIZED_TIME']).mean(numeric_only=True).reset_index()
            df_grouped_std = df_data_filtered.groupby(by=['file', 'NORMALIZED_TIME']).sem(numeric_only=True).reset_index()
            df_grouped_mean['COUNT'] =df_data_filtered.groupby(by=['file', 'NORMALIZED_TIME']).count()['LABEL'].values
            df_grouped_mean['FORCE_RANGE_LOW'] = force_range[0]
            df_grouped_mean['FORCE_RANGE_HIGH'] = force_range[1]

            df_results_from_averaged_tracks = pd.concat([df_results_from_averaged_tracks, df_grouped_mean], ignore_index=True)

            # Save the averaged data to a CSV file
            df_grouped_mean[['NORMALIZED_TIME', displacement_column, 'FORCE [pN]']].to_csv(f'{dir_plots}/results/averaged_tracks_{force_range[0]}-{force_range[1]}pN_{subtr_bck_label}.csv', index=False)

            plt.figure(figsize=(6, 5), dpi=200)
            count = len(df_data_filtered.groupby(['file', 'TRACK_ID', 'PULSE_NUMBER']))
            time_grouped = df_grouped_mean['NORMALIZED_TIME'].values

            if len(time_grouped) == 0:
                continue
            displacement_grouped = df_grouped_mean[displacement_column].values

            displacement_grouped_std = df_grouped_std[displacement_column].values
            average_force_grouped = np.average(df_grouped_mean.loc[(df_grouped_mean['MAGNET_STATUS']==1), 'FORCE [pN]'].values)

            print(time_grouped)
            print(displacement_grouped)

            plt.plot(time_grouped, displacement_grouped, '.-', color=colors_TUD['dunkelblau'])

            plt.fill_between(
            time_grouped,
            displacement_grouped - displacement_grouped_std, 
            displacement_grouped + displacement_grouped_std,
            color=colors_TUD['dunkelblau'], alpha=0.2)

            ##### fit ######
            t_1 = time_grouped[np.argmax(displacement_grouped)]
            x_fit = np.linspace(0, np.max(time_grouped), len(time_grouped))

            # # weights for a better fit
            # sigma = np.ones_like(displacement_grouped)
            # sigma[:4] = 0.3
            # window = 8
            # sigma[7:12] = 0.3*np.ones(5)
            
            # yfit, popt, pcov = get_fit_jeff_full(x_fit, time_grouped, displacement_grouped,
            #                 np.average(df_grouped_mean.loc[(df_grouped_mean['MAGNET_STATUS']==1), 'FORCE [pN]'].values), t_1, sigma=sigma)
            
            # plt.plot(x_fit, yfit, 'k-', linewidth=1, alpha=0.8, zorder=10)

            # plt.text(1.05, 0.1 + 0.7, f'Interphase \n $k$ = {popt[0]:.2f} $\\pm$ {np.sqrt(pcov[0][0]):.2f} pN/$\\mathrm{{\\mu m}}$\n$\\gamma_1$ = {popt[1]:.2f} $\\pm$ {np.sqrt(pcov[1][1]):.2f}  pN s/$\\mathrm{{\\mu m}}$\n$\\gamma_2$ = {popt[2]:.2f} $\\pm$ {np.sqrt(pcov[2][2]):.2f}  pN s/$\\mathrm{{\\mu m}}$', transform=plt.gca().transAxes, fontsize=10, bbox=dict(facecolor='white', alpha=0.8))


            # plot all tracks 
            for file in df_data_filtered['file'].unique():
                print(file)
                filename = file.split('/')[-1].split('.')[0]
                for track in df_data_filtered[df_data_filtered['file']==file]['TRACK_ID'].unique():
                    for pulse in df_data_filtered[(df_data_filtered['file']==file)&(df_data_filtered['TRACK_ID']==track)]['PULSE_NUMBER'].unique():
                        df = df_data_filtered[(df_data_filtered['file']==file)&(df_data_filtered['TRACK_ID']==track)&(df_data_filtered['PULSE_NUMBER']==pulse)]
                        df = df.sort_values(by='NORMALIZED_TIME', ascending=True)
                        plt.plot(df['NORMALIZED_TIME'], df[displacement_column], '-', color=colors_TUD['dunkelblau'], alpha=0.02)

                plt.xlabel('Time (s)')
                plt.ylabel('Displacement ($\\mathrm{\\mu}$m)')
                plt.title(f'Force range {force_range} pN')
                # plt.legend(loc='upper right')
                # plt.ylim(0, 3)
                # plt.xlim(0, 19.5)
                # plt.yscale('log')
                plt.tight_layout()
                plt.savefig(f'{dir_plots}/results/result_displacement_curve_averaged_{filename[:16]}_{force_range[0]}-{force_range[1]}pN_{subtr_bck_label}.svg', format='svg')
                plt.savefig(f'{dir_plots}/results/result_displacement_curve_averaged_{filename[:16]}_{force_range[0]}-{force_range[1]}pN_{subtr_bck_label}.png')

    df_results_from_averaged_tracks.to_csv(f'{dir_plots}/results/averaged_tracks_per_force_range_all.csv', index=False)

if __name__ == '__main__':
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Process magnetic tweezers data and generate extended measurements.')
    parser.add_argument('config', type=str, help='Path to the configuration file')
    
    # Run the main function with the provided config file
    args = parser.parse_args()
    main(args.config)
    print('All done! :)')
