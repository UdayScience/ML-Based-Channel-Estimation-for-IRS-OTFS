import torch
import numpy as np
import math
import time
import h5py
from tqdm import tqdm
import os

# ============================================================
#                 CHANNEL GENERATOR
# ============================================================

def generate_dd_channel_torch(N, M, car_fre, delta_f, T, max_speed, profile, device):

    one_delay_tap   = 1 / (M * delta_f)
    one_doppler_tap = 1 / (N * T)

    profile = profile.upper()

    if profile == 'EPA':
        delays = torch.tensor([0,30,70,90,110,190,410], device=device) * 1e-9
        pdp    = torch.tensor([0,-1,-2,-3,-8,-17.2,-20.8], device=device)
    elif profile == 'EVA':
        delays = torch.tensor([0,30,150,310,370,710,1090,1730,2510], device=device) * 1e-9
        pdp    = torch.tensor([0,-1.5,-1.4,-3.6,-0.6,-9.1,-7,-12,-16.9], device=device)
    elif profile == 'ETU':
        delays = torch.tensor([0,50,120,200,230,500,1600,2300,5000], device=device) * 1e-9
        pdp    = torch.tensor([-1,-1,-1,0,0,0,-3,-5,-7], device=device)
    elif profile == 'CHOCKS':
        delays = torch.tensor([0, one_delay_tap, one_delay_tap, one_delay_tap, one_delay_tap], device=device)
        pdp    = torch.tensor([-1,-2,-10,-15,-30], device=device)
    else:
        raise ValueError("Unknown channel profile")

    taps = len(delays)

    delay_taps = torch.round(delays / one_delay_tap).long()

    pow_prof = torch.pow(10.0, pdp / 10.0)
    pow_prof = pow_prof / pow_prof.sum()

    chan_coef = torch.sqrt(pow_prof) * (torch.randn(taps, device=device) + 1j*torch.randn(taps, device=device)) * math.sqrt(0.5)

    max_UE_speed = max_speed * (1000/3600)
    Doppler_vel = (max_UE_speed * car_fre) / 299792458

    max_Doppler_tap = Doppler_vel / one_doppler_tap

    Doppler_taps = torch.abs(torch.round(max_Doppler_tap * 0.25 * torch.cos(2*math.pi*torch.rand(taps, device=device)))).long()
    doppler_vel = Doppler_taps / one_doppler_tap

    return chan_coef, delay_taps, Doppler_taps, taps, delays, doppler_vel


# ============================================================
#              FAST OPERATOR CHANNEL APPLY
# ============================================================

def apply_dd_channel_fast(X, h, g, delay_h, delay_g, Doppler_h, Doppler_g, delays_h, delays_g, doppler_h, doppler_g):

    M, N = X.shape
    Y = torch.zeros_like(X)

    used = set()

    for q in range(len(g)):
        for p in range(len(h)):

            k = (Doppler_h[p] + Doppler_g[q]).item()
            m = (delay_h[p]   + delay_g[q]).item()

            if (m,k) in used:
                continue
            used.add((m,k))

            h_eff = g[q] * h[p] * torch.exp(-1j * 2 * math.pi * (
                        doppler_g[q]*delays_g[q] +
                        doppler_h[p]*(delays_h[p] + delays_g[q])
                    ))

            Y += h_eff * torch.roll(X, shifts=(m, k), dims=(0,1))

    return Y


# ============================================================
#                  NOISE FUNCTION
# ============================================================

def add_awgn_to_y(X, snr_db=20):
    X_complex = X[:, 0, :, :] + 1j * X[:, 1, :, :]
    sig_power = np.mean(np.abs(X_complex)**2)
    snr_linear = 10**(snr_db / 10.0)
    noise_power = sig_power / snr_linear
    noise_std = np.sqrt(noise_power / 2)

    noise_real = np.random.normal(0, noise_std, X[:, 0, :, :].shape)
    noise_imag = np.random.normal(0, noise_std, X[:, 1, :, :].shape)

    X_noisy = np.copy(X)
    X_noisy[:, 0, :, :] += noise_real.astype(np.float32)
    X_noisy[:, 1, :, :] += noise_imag.astype(np.float32)
    return X_noisy


# ============================================================
#           LOADER FOR TORCH HDF5 DATASET
# ============================================================

def load_and_group_from_h5(h5_file_path, snr_db=20):

    with h5py.File(h5_file_path, 'r') as f:

        y_all = f["y_p"][:]    # [num_runs, M, N, num_L] complex64
        h_all = f["h_w"][:]    # [num_runs, M, N, num_L] complex64

        L_values = f["L_values"][:]
        l_p = int(f["l_p"][()])
        k_p = int(f["k_p"][()])

    num_runs, M, N, num_L = y_all.shape

    print("Loaded dataset:")
    print("y_p shape:", y_all.shape)
    print("h_w shape:", h_all.shape)
    print("L_values:", L_values)

    # =====================================================
    # For each L-index, create a dataset group
    # =====================================================

    irs_groups = {}
    irs_l_values = {}
    final_data = {}

    for j in range(num_L):

        L_val = int(L_values[j])
        irs_l_values[j] = L_val

        # Extract all runs for this L
        Y = y_all[:, :, :, j]    # [num_runs, M, N]
        # H = h_all[:, :, :, j]    # [num_runs, M, N]

        # Convert to (num_runs, 2, M, N)
        Y_ri = np.zeros((num_runs, 2, M, N), dtype=np.float32)
        H_ri = np.zeros((num_runs, 2, M, N), dtype=np.float32)

        Y_ri[:, 0, :, :] = Y.real
        Y_ri[:, 1, :, :] = Y.imag

        # H_ri[:, 0, :, :] = H.real
        # H_ri[:, 1, :, :] = H.imag

        # Store clean signal (label)
        irs_groups[j] = Y_ri

        # Add noise to received signal (input)
        final_data[f"irs_config_L{L_val}"] = add_awgn_to_y(Y_ri, snr_db)

    return irs_groups, final_data, irs_l_values, l_p, k_p



# ============================================================
#           LOADER FOR TORCH MAT DATASET
# ============================================================

def load_and_group_from_mat(mat_file_path, snr_db=20):
    with h5py.File(mat_file_path, 'r') as mat:
        # 1. Access the struct fields
        # In MATLAB -v7.3, structs are groups. Fields are datasets of references.
        struct_group = mat['all_data']
        l_p = mat['l_p'][()].flatten() 
        k_p = mat['k_p'][()].flatten() 
        # .flatten() ensures we have a 1D list of references
        y_refs = struct_group['y_p'][()].flatten() 
        l_value_refs = struct_group['L_values'][()].flatten()

        num_cells = len(y_refs)
        
        # --- FIX: Handle the Reference Array ---
        # y_refs[0] is a numpy array. We take [0] to get the actual HDF5 Reference.
        first_data = mat[y_refs[0]] 
        
        # Check if it's complex (structured) or just real
        if 'real' in first_data.dtype.names:
            r_sample = first_data['real']
        else:
            r_sample = first_data[()] # Fallback if not complex
        
        # Handle singleton dimensions (M, N) -> (1, M, N)
        if r_sample.ndim == 2:
            r_sample = r_sample[np.newaxis, :, :]
            
        num_configs = r_sample.shape[0] 
        height, width = r_sample.shape[1], r_sample.shape[2]
        
        irs_groups = {}
        irs_l_values = {} 

        for j in range(num_configs):
            irs_groups[j] = np.zeros((num_cells, 2, height, width), dtype=np.float32)

        # 2. Extract and Sort
        for i in range(num_cells):
            # Resolve the specific reference for this index
            y_data = mat[y_refs[i]]
            l_data = mat[l_value_refs[i]][()] # Scalar or vector of L values
            
            # Extract real/imag parts
            if 'real' in y_data.dtype.names:
                r_parts = y_data['real']
                i_parts = y_data['imag']
            else:
                r_parts = y_data[()]
                i_parts = np.zeros_like(r_parts)

            if r_parts.ndim == 2:
                r_parts = r_parts[np.newaxis, :, :]
                i_parts = i_parts[np.newaxis, :, :]

            for j in range(num_configs):
                irs_groups[j][i, 0, :, :] = r_parts[j, :, :]
                irs_groups[j][i, 1, :, :] = i_parts[j, :, :]
                
                # Extract L value (handling MATLAB's potential 2D storage of scalars)
                l_val_vector = l_data.flatten()
                irs_l_values[j] = int(l_val_vector[j])

        # 3. Add Noise
        final_data = {}
        for j in range(num_configs):
            L_val = irs_l_values[j]
            final_data[f"irs_config_L{L_val}"] = add_awgn_to_y(irs_groups[j], snr_db)
        
        return irs_groups, final_data, irs_l_values, l_p, k_p
    


def load_dataset_auto(path, snr_db=20):

    ext = os.path.splitext(path)[1].lower()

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

    elif ext == ".mat":
        print("Detected MATLAB .mat file.")
        return load_and_group_from_mat(path, snr_db)

    else:
        raise RuntimeError("Unknown file type!")

# ============================================================
#                     MAIN SCRIPT
# ============================================================

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ================== PARAMETERS ==================
    N = 20
    M = 20
    length_ZP = M // 4

    car_fre = 4e9
    delta_f = 3.75e3
    T = 1 / delta_f

    max_speed = 500
    L_values = [10, 15, 20]
    num_runs = 15000

    profile_h = 'CHOCKS'
    profile_g = 'CHOCKS'

    # ================== PILOT ==================
    l_p = int(math.ceil(M/2) - length_ZP)
    k_p = int(math.ceil(N/2))

    X = torch.zeros(M, N, dtype=torch.complex64, device=device)
    X[l_p-1, k_p-1] = 1.0

    # ================== HDF5 FILE ==================
    num_L = len(L_values)
    save_path = "./Dataset/IRS_OTFS_Dataset.h5"

    f = h5py.File(save_path, "w")

    dset_y = f.create_dataset("y_p", shape=(num_runs, M, N, num_L), dtype=np.complex64)
    dset_h = f.create_dataset("h_w", shape=(num_runs, M, N, num_L), dtype=np.complex64)

    f.create_dataset("L_values", data=np.array(L_values))
    f.create_dataset("l_p", data=l_p)
    f.create_dataset("k_p", data=k_p)

    print("HDF5 file created:", save_path)

    # ================== MAIN LOOP ==================
    for run in tqdm(range(num_runs)):

        y_list = []
        h_list = []

        for L in L_values:

            Y_sum = torch.zeros_like(X)
            h_w_sum = torch.zeros_like(X)

            for _ in range(L):

                h, dh, Doph, taps_h, delays_h, dop_h = generate_dd_channel_torch(
                    N, M, car_fre, delta_f, T, 0, profile_h, device
                )

                g, dg, Dopg, taps_g, delays_g, dop_g = generate_dd_channel_torch(
                    N, M, car_fre, delta_f, T, max_speed, profile_g, device
                )

                phi = torch.exp(1j * 2 * math.pi * torch.rand(1, device=device))

                Y = apply_dd_channel_fast(X, h, g, dh, dg, Doph, Dopg, delays_h, delays_g, dop_h, dop_g)

                Y_sum += Y * phi
                h_w_sum += Y * phi

            # Compute channel power
            power = torch.sum(torch.abs(h_w_sum)**2)

            # Avoid division by zero
            power = torch.clamp(power, min=1e-12)

            # Normalize channel to unit energy
            norm = torch.sqrt(power)

            h_w_sum = h_w_sum / norm
            Y_sum   = Y_sum   / norm

            y_list.append(Y_sum)
            h_list.append(h_w_sum)

        # ===== Write to disk =====
        dset_y[run] = torch.stack(y_list, dim=2).cpu().numpy()
        dset_h[run] = torch.stack(h_list, dim=2).cpu().numpy()

    f.close()
    print("Dataset saved to:", save_path)

# ============================================================
#                       RUN
# ============================================================

if __name__ == "__main__":
    main()
