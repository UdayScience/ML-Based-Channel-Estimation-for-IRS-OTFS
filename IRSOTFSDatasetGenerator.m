function [chan_coef,delay_taps,Doppler_taps,taps,delays,doppler_vel] = ...
    Generate_delay_Doppler_channel_parameters(N, M, car_fre, delta_f, T, max_speed, profile)

    one_delay_tap   = 1/(M*delta_f);
    one_doppler_tap = 1/(N*T);

    %% ===== Select delay profile =====
    switch upper(profile)
        case 'EPA'
            delays = [0 30 70 90 110 190 410]*1e-9;
            pdp    = [0 -1.0 -2.0 -3.0 -8.0 -17.2 -20.8];
        case 'EVA'
            delays = [0 30 150 310 370 710 1090 1730 2510]*1e-9;
            pdp    = [0 -1.5 -1.4 -3.6 -0.6 -9.1 -7.0 -12.0 -16.9];
        case 'ETU'
            delays = [0 50 120 200 230 500 1600 2300 5000]*1e-9;
            pdp    = [-1 -1 -1 0 0 0 -3 -5 -7];
        case 'CHOCKS'
            delays = [0 one_delay_tap one_delay_tap one_delay_tap one_delay_tap];
            pdp    = [-1 -2 -10 -15 -30];
        otherwise
            error('Unknown channel profile!');
    end

    %% ===== Taps =====
    taps = length(delays);
    delay_taps = round(delays / one_delay_tap);

    %% ===== Power profile =====
    pow_prof = 10.^(pdp/10);
    pow_prof = pow_prof/sum(pow_prof);

    %% ===== Channel coefficients =====
    chan_coef = sqrt(pow_prof) .* (sqrt(1/2) * (randn(1,taps) + 1i*randn(1,taps)));

    %% ===== Doppler =====
    max_UE_speed = max_speed*(1000/3600);
    Doppler_vel  = (max_UE_speed * car_fre) / 299792458;

    max_Doppler_tap = Doppler_vel / one_doppler_tap;

    Doppler_taps = abs(round(max_Doppler_tap * 0.25 * cos(2*pi*rand(1,taps))));
    doppler_vel  = Doppler_taps / one_doppler_tap;
end


clear; clc;

%% ===== System Parameters =====
N = 20;               % N: number of symbols in time
M = 20;               % M: number of subcarriers in frequency
length_ZP = M/4;       % ZP length  should be set to greater than or equal to maximum value of delay_taps

car_fre = 4e9;       % Carrier frequency
delta_f = 3.75e3;    % subcarrier spacing: 15 KHz
T = 1/delta_f;       % one time symbol duration in OTFS frame

max_speed = 500;     % km/hr
L_values = [10 15 20];
num_runs = 15000;

profile_h = 'CHOCKS';   % IRS-Tx channel (static)
profile_g = 'CHOCKS';   % Tx-Rx channel (mobile)

%% ===== DFT Matrices =====
Fn = dftmtx(N); Fn = Fn ./ norm(Fn);
Fm = dftmtx(M); Fm = Fm ./ norm(Fm);

%% ===== Pilot =====
l_p = ceil(M/2) - length_ZP;
k_p = ceil(N/2);

X = zeros(M,N);
X(l_p, k_p) = 1;
X_tilda = X * Fn';
s = reshape(X_tilda, N*M, 1);

%% ===== Dataset =====
all_data = struct('y_p', {}, 'h_w', {}, 'L_values', {});

%% ===== Main Monte Carlo Loop =====
for run = 1:num_runs
    tic;

    y_p_L = cell(1, length(L_values));
    h_w_L = cell(1, length(L_values));

    for L_index = 1:length(L_values)
        L = L_values(L_index);

        H_sum = zeros(N*M);
        h_w_sum = zeros(M,N);

        for l = 1:L
            
            max_speed_h = 0;

            %% === Generate channels ===
            [h, delay_h, Doppler_h, taps_h, delays_h, doppler_vel_h] = ...
                Generate_delay_Doppler_channel_parameters(N,M,car_fre,delta_f,T,max_speed_h,profile_h);

            [g, delay_g, Doppler_g, taps_g, delays_g, doppler_vel_g] = ...
                Generate_delay_Doppler_channel_parameters(N,M,car_fre,delta_f,T,max_speed,profile_g);

            %% === Random phase ===
            theta = pi * rand();
            phi = exp(1i*2*theta);

            %% === Build channel matrix ===
            H = zeros(N*M);
            h_w = zeros(M,N);

            used = zeros(M,N);

            for q = 1:taps_g
                for p = 1:taps_h

                    k = Doppler_h(p) + Doppler_g(q) + 1;
                    m = delay_h(p)   + delay_g(q)   + 1;

                    if used(m,k) == 0
                        used(m,k) = 1;

                        h_eff = g(q)*h(p) * exp(-1i*2*pi*( ...
                            doppler_vel_g(q)*delays_g(q) + doppler_vel_h(p)*(delays_h(p)+delays_g(q)) ));

                        h_w(m,k) = h_eff;

                        H = H + h_eff * kron( ...
                            circshift(eye(N), k-1, 1), ...
                            circshift(eye(M), m-1, 1));
                    end
                end
            end

            H_sum = H_sum + H * phi;
            h_w_sum = h_w_sum + h_w * phi;
        end

        %% === Apply channel ===
        y = reshape(H_sum * X(:), M, N);

        y_p_L{L_index} = y;
        h_w_L{L_index} = h_w_sum;
    end

    %% ===== Stack to 3D =====
    num_L = numel(L_values);
    y_stack = zeros(M,N,num_L);
    h_stack = zeros(M,N,num_L);

    for i = 1:num_L
        y_stack(:,:,i) = y_p_L{i};
        h_stack(:,:,i) = h_w_L{i};
    end

    %% ===== Store =====
    all_data(run).y_p = y_stack;
    all_data(run).h_w = h_stack;
    all_data(run).L_values = L_values;

    disp(['Run ', num2str(run), ' done in ', num2str(toc), ' sec']);
end

%% ===== Save =====
save('/MATLAB Drive/MTech/Dataset/IRS_OTFS_Dataset.mat', ...
     'all_data','l_p','k_p','-v7.3');

disp('Dataset saved successfully.');
