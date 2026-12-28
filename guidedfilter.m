function q = guidedfilter(I, p, r, epsilon_gf)
% Local linear guided filtering (He, Sun, and Tang, ECCV 2010).
% Truncated windows are normalized by their in-bounds sample counts.

count = boxfilter(ones(size(I)), r);
local_mean = @(x) boxfilter(x, r) ./ count;

mean_I = local_mean(I);
mean_p = local_mean(p);
variance = local_mean(I.^2) - mean_I.^2;
covariance = local_mean(I.*p) - mean_I.*mean_p;

slope = covariance ./ (variance + epsilon_gf);
intercept = mean_p - slope.*mean_I;
q = I.*local_mean(slope) + local_mean(intercept);
end
