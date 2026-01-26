from IRSOTFSDatasetGenerator import load_and_group_from_h5,load_and_group_from_mat
import os
import h5py

def load_dataset_auto(path, snr_db=20):

    ext = os.path.splitext(path)[1].lower()

    # -----------------------------
    # Case 1: New Torch HDF5 file
    # -----------------------------
    if ext in [".h5", ".hdf5"]:

        with h5py.File(path, "r") as f:
            keys = list(f.keys())

        # New format has direct datasets
        if "y_p" in keys and "h_w" in keys:
            print("Detected NEW Torch HDF5 dataset format.")
            return load_and_group_from_h5(path, snr_db)

        # Old MATLAB -v7.3 format is also HDF5 but has all_data struct
        elif "all_data" in keys:
            print("Detected OLD MATLAB HDF5 (.mat) dataset format.")
            return load_and_group_from_mat(path, snr_db)

        else:
            raise RuntimeError("Unknown HDF5 file structure!")

    # -----------------------------
    # Case 2: Old MATLAB .mat
    # -----------------------------
    elif ext == ".mat":
        print("Detected MATLAB .mat file.")
        return load_and_group_from_mat(path, snr_db)

    else:
        raise RuntimeError("Unknown file type!")

path = "./Dataset/IRS_OTFS_Dataset.mat"

irs_groups, datasets, l_map, l_p, k_p = load_dataset_auto(path, snr_db=20)


# Example usage
first_idx = 0
first_L_val = l_map[first_idx]

X = datasets[f"irs_config_L{first_L_val}"]   # noisy received
Y = irs_groups[first_idx]                    # clean signal (label)

print("\nResults:")
print("Mapping index → L:", l_map)
print("l_p:", l_p, "k_p:", k_p)
print("Input X shape:", X.shape)   # (num_runs, 2, M, N)
print("Label Y shape:", Y.shape)   # (num_runs, 2, M, N)