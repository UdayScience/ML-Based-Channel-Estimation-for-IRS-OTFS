from IRSOTFSDatasetGenerator import load_dataset_auto

path = "./Dataset/IRS_OTFS_Dataset.mat"

irs_groups, datasets, l_map, l_p, k_p = load_dataset_auto(path, snr_db=20)

print("Mapping index → L:", l_map)

# Example usage
first_idx = 0
first_L_val = l_map[first_idx]

X = datasets[f"irs_config_L{first_L_val}"]   # noisy received
Y = irs_groups[first_idx]                    # clean signal (label)

print("\nResults:")
print("l_p:", l_p, "k_p:", k_p)
print("Input X shape:", X.shape)   # (num_runs, 2, M, N)
print("Label Y shape:", Y.shape)   # (num_runs, 2, M, N)