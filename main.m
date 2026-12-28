%% EWRD: Entropy-Weighted Low-Light Image Enhancement
clear;
clc;
totalTimer = tic;

%% 1. Input and output
projectDir = fileparts(mfilename('fullpath'));
addpath(projectDir);
inputPath = fullfile(projectDir, 'input');  % Folder or single image/MAT file
outputDir = fullfile(projectDir, 'results');
mkdir(outputDir);

%% 2. Experimental parameters
alpha = 0.01;
beta = 0.01;
delta = 10;
sigma1 = 10;
gamma = 2.2;
mu0 = 1;
sigma3 = 1.5;
grad_threshold = 10/255;
diff_tol = 1e-3;

% Map paper notation to the existing function interface.
para.beta = alpha;
para.omega = beta;
para.delta = delta;
para.lambda = sigma1;
para.u = mu0;
para.ro = sigma3;
para.epsilon = grad_threshold;
para.epsilon_stop_R = diff_tol;
para.epsilon_stop_L = diff_tol;
% sigma2 = 10, lambda = 0.1, epsilon = 15 and 20 diffusion steps
% are defined in color_constancy_withLSTM.m.

%% 3. EWRD enhancement
files = dir(inputPath);
files = files(~[files.isdir]);

for i = 1:numel(files)
    fileTimer = tic;
    filePath = fullfile(files(i).folder, files(i).name);
    [~, stem, ext] = fileparts(filePath);

    if strcmpi(ext, '.mat')
        data = load(filePath, 'srgb');
        S = im2double(data.srgb);
    else
        S = im2double(imread(filePath));
    end

    [R_star, L_star, N] = color_constancy_withLSTM(S, para);
    S_star = R_star .* L_star.^(1/gamma);

    elapsedSeconds = toc(fileTimer);
    resultStem = [stem, '_', lower(ext(2:end)), '_EWRD'];
    imwrite(S_star, fullfile(outputDir, [resultStem, '.png']));
    save(fullfile(outputDir, [resultStem, '.mat']), ...
        'R_star', 'L_star', 'N', 'S_star', 'para', 'gamma', 'elapsedSeconds');
    fprintf('%s: %.2f s\n', files(i).name, elapsedSeconds);
end

toc(totalTimer);
