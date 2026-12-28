function box_sum = boxfilter(image_in, r)
% Sum the in-bounds samples in each square neighborhood.
box_sum = imboxfilt(image_in, 2*r+1, 'Padding', 0, 'NormalizationFactor', 1);
end
