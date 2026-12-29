function S_ewagf = EWAGF(S)
% Entropy-weighted adaptive guided filtering (Eqs. 1-4).
% Guided filtering: He, Sun, and Tang, ECCV 2010.

%% Entropy weights
    contrast = std2(S);
    brightness = mean(S(:));
    detail = std2(gradient(S));
    m_1 = contrast;
    m_2 = brightness;
    m_3 = detail;
    e_1 = -m_1 * log(m_1) - (1 - m_1) * log(1 - m_1);
    e_2 = -m_2 * log(m_2) - (1 - m_2) * log(1 - m_2);
    e_3 = -m_3 * log(m_3) - (1 - m_3) * log(1 - m_3);
    e_sum = e_1 + e_2 + e_3;
    w_e_1 = (1 - e_1) / (3 - e_sum);
    w_e_2 = (1 - e_2) / (3 - e_sum);
    w_e_3 = (1 - e_3) / (3 - e_sum);
    w_e = w_e_1*m_1 + w_e_2*m_2 + w_e_3*m_3;

%% Guided filtering with truncated-window box sums
    r = 16;
    epsilon_gf = 1e-3;
    count = imboxfilt(ones(size(S,1),size(S,2)), 2*r+1, ...
        'Padding', 0, 'NormalizationFactor', 1);
    local_mean = @(x) imboxfilt(x, 2*r+1, 'Padding', 0, ...
        'NormalizationFactor', 1) ./ count;

    f_S = zeros(size(S), 'like', S);
    for c = 1:3
        I = S(:,:,c);
        mean_I = local_mean(I);
        variance = local_mean(I.^2) - mean_I.^2;
        covariance = local_mean(I.*I) - mean_I.*mean_I;
        slope = covariance ./ (variance + epsilon_gf);
        intercept = mean_I - slope.*mean_I;
        f_S(:,:,c) = I.*local_mean(slope) + local_mean(intercept);
    end

%% Entropy-weighted enhancement
    S_ewagf = (S - f_S) * (1+w_e) + f_S;
end
