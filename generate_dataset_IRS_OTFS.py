import torch
import numpy as np
import math
import time
import h5py
from tqdm import tqdm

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
    save_path = "IRS_OTFS_Dataset.h5"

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
