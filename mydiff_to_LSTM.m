function [D_diff,net] = mydiff_to_LSTM(L, num_diffusion_steps, lambda, epsilon)
    % Notation: L = illumination; D_diff = last forward-diffusion state; D_L = state sequence.
    % lambda and epsilon are the diffusion parameters (Eqs. 10-12); t is the diffusion time index.
    % Channel suffix _ch1/_ch2/_ch3 distinguishes RGB channels from the paper time superscript.
    % Allocate the forward diffusion sequence.
    % Illumination is an H-by-W-by-3 array.
    [H, W, ~] = size(L);
    D_L = zeros(H, W, 3, num_diffusion_steps);

    L_ch1 = L(:,:,1);
    L_ch2 = L(:,:,2);
    L_ch3 = L(:,:,3);

    % Perona-Malik diffusion.
    for t = 1:num_diffusion_steps
        % Compute spatial gradients by central differences.
        [gx_ch1, gy_ch1] = gradient(L_ch1);
        [gx_ch2, gy_ch2] = gradient(L_ch2);
        [gx_ch3, gy_ch3] = gradient(L_ch3);
        % Compute the diffusion coefficients.
        grad_L_mag_ch1 = sqrt(gx_ch1.^2 + gy_ch1.^2);
        grad_L_mag_ch2 = sqrt(gx_ch2.^2 + gy_ch2.^2);
        grad_L_mag_ch3 = sqrt(gx_ch3.^2 + gy_ch3.^2);
        g_ch1 = exp(-(grad_L_mag_ch1 / lambda).^2/epsilon^2);
        g_ch2 = exp(-(grad_L_mag_ch2 / lambda).^2/epsilon^2);
        g_ch3 = exp(-(grad_L_mag_ch3 / lambda).^2/epsilon^2);
        % Apply the diffusion update.
       L_ch1 = L_ch1 + lambda * divergence(g_ch1 .* gx_ch1, g_ch1 .* gy_ch1);
       L_ch2 = L_ch2 + lambda * divergence(g_ch2 .* gx_ch2, g_ch2 .* gy_ch2);
       L_ch3 = L_ch3 + lambda * divergence(g_ch3 .* gx_ch3, g_ch3 .* gy_ch3);

        % Store each diffusion state.
        D_L(:, :, :, t) = cat(3, L_ch1, L_ch2, L_ch3);
    end
    D_diff = cat(3, L_ch1, L_ch2, L_ch3);
    clear g_ch1 g_ch2 g_ch3 grad_L_mag_ch1 grad_L_mag_ch2 grad_L_mag_ch3 gx_ch1 gx_ch2 gx_ch3 gy_ch1 gy_ch2 gy_ch3 L_ch1 L_ch2 L_ch3 L
    % Learn the reverse diffusion transition.
    num_diffusion_states = size(D_L, 4);
    D_L_flat = reshape(D_L, H * W * 3, num_diffusion_states);
    % Flatten D_L for LSTM input; X_train/Y_train and X_val/Y_val are adjacent reverse-time pairs (Eq. 20).
    num_train_states = 0.8*num_diffusion_steps;
    X_train = D_L_flat(:, 2:num_train_states);
    Y_train = D_L_flat(:, 1:num_train_states-1);
    X_val = D_L_flat(:, num_train_states+1:end);
    Y_val = D_L_flat(:, num_train_states:end-1);
    num_features = H * W * 3;
    num_responses = H * W * 3;
    num_hidden_units = 12;
    layers = [ ...
        sequenceInputLayer(num_features)
        lstmLayer(num_hidden_units,'OutputMode','sequence')
        fullyConnectedLayer(num_responses)
        regressionLayer];
    % Configure training.
    options = trainingOptions( ...
        'adam', ...
        'MaxEpochs',300, ...
        'MiniBatchSize',4,...
        'ValidationData', {X_val, Y_val}, ...
        'ValidationFrequency',20, ...
        'ValidationPatience',5, ...
        'GradientThreshold',1, ...
        'InitialLearnRate',0.005, ...
        'LearnRateSchedule','piecewise', ...
        'LearnRateDropPeriod',125, ...
        'LearnRateDropFactor',0.2, ...
        'Verbose',0, ...
        'ExecutionEnvironment','cpu',...
        'Plots','training-progress');
    % Train the LSTM.
    net = trainNetwork(X_train, Y_train, layers, options);
end
