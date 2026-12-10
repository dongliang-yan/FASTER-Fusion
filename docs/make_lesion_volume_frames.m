%% Frames for the "SWE lesion volume" part of the FASTER Fusion demo movie
% Shows, step by step, how the lesion volume of the paper is measured
% from the SWE volume that FASTER Fusion exports (the paper's Fig. 8/9, FASTER-AIR Type III):
%   1 the SWE volume            2 reverberation removed       3 blurred-sphere fit (finds the lesion)
%   4 boundary: a share of the way from the local background to the lesion
%   5 protrusions trimmed       6 voxels counted plane by plane -> volume      7 the result, turning
% Every number on the frames comes from SWE_Processing run on the raw export, the same call as the paper.
% Raw data : ../../Data/2_SWE_Stepped/FASTER_Acquisition/Type_3.mat  (FASTER Fusion SWE export,
%            reconstructed from 2026-09-23_SWE/Phantom with that session's SWE_Calibration_-2+.mat)
% Output   : lesion_volume_frames/*.png (1920 x 1080), read by make_demo_paper.py
% Takes about 4 minutes.

close all; clear; clc;

here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..', '..');
addpath(fullfile(root, 'Analysis', 'SWE_Processing'));
out = fullfile(here, 'lesion_volume_frames');
if ~exist(out, 'dir'), mkdir(out); end
delete(fullfile(out, '*.png'));

%% Process the volume: the lesion as in the paper, and the same before protrusions are trimmed
R = SWE_Processing(fullfile(root, 'Data', '2_SWE_Stepped', 'FASTER_Acquisition', 'Type_3.mat'));
if ~isfield(R, 'lesion') || isempty(R.lesion), R.lesion = SWE_Processing('lesion', R); end
L  = R.lesion;
L0 = SWE_Processing('lesion', R, 'TrimMm', 0);
[az0, el0] = SWE_Processing('bestview', {R});
close all;

T = readtable(fullfile(root, 'Paper_Figures', 'Results', 'Fig09_SWE_values.csv'), 'TextType', 'string');
stage = T(T.type == "Type III" & T.rig == "Linear stage", :);       % the same inclusion on the linear stage

V  = double(R.vel);                                  % shear wave speed, m/s  (depth x lateral x elevation)
Vr = V;  Vr(L.reverb.mask) = NaN;                    % reverberation removed
F  = L.fitted;                                       % blurred-sphere fit
vox = R.voxel_mm3;
c  = L.centroid_mm;                                  % lesion centre [depth lateral elevation], mm
z = R.z_mm(:) - c(1);  x = R.x_mm(:) - c(2);  y = R.y_mm(:) - c(3);
nz = numel(z);  nx = numel(x);  ny = numel(y);
[~, kz] = min(abs(z));  [~, kx] = min(abs(x));  [~, ky] = min(abs(y));
lim = [x([1 end]) y([1 end]) z([1 end])]';  lim = sort(lim, 2);       % [x; y; z] limits, mm from the centre
cl = [1 4.5];  cmap = jet(256);  FONT = 'Arial';
lesionCol = cmap(min(max(round((L.sws.value - cl(1))/(cl(2) - cl(1))*255) + 1, 1), 256), :);
pct = round(100*abs(L.deltaV)/abs(L.lesionLevel - F.cbg));          % the edge, as a share of the contrast
inY = find(squeeze(any(any(L.mask, 1), 2)))';                       % elevation planes holding lesion

steps = {'The SWE volume from FASTER Fusion', 'Remove reverberation', 'Find the lesion: blurred-sphere fit', ...
         'Draw the boundary', 'Trim protrusions', 'Count the voxels'};
info = {sprintf('%d x %d x %d voxels of %.2f x %.2f x %.2f mm\n%.1f x %.1f x %.1f mm measured, shear wave speed in m/s', ...
                nz, nx, ny, R.dz_mm, R.dx_mm, R.dy_mm, diff(lim(3,:)), diff(lim(1,:)), diff(lim(2,:))), ...
        sprintf('%d patches seeded above %.0f m/s, followed down to\n%.2f m/s and grown by 1 mm: %.1f%% of the box removed', ...
                L.reverb.patches, L.reverb.seed, L.reverb.grow, 100*L.reverb.fraction), ...
        sprintf('a sphere of uniform speed in a sloping background, blurred:\n%s lesion, %.1f mm across, %.2f m/s inside vs %.2f m/s outside', ...
                upper(F.polarity), 2*F.R, F.cin, F.cbg), ...
        sprintf('joined voxels %d%% of the way from the local background\nto the lesion (%.2f m/s below it): %.0f mm^3', ...
                pct, abs(L.deltaV), nnz(L0.mask)*vox), ...
        sprintf('anything joined on through a neck under %.1f mm\nis cut off: %.0f mm^3 removed', L.trim.width, L.trim.removed_mm3), ...
        sprintf('volume = number of voxels x voxel volume\n%.2f x %.4f x %.2f mm = %.4f mm^3 per voxel', R.dz_mm, R.dx_mm, R.dy_mm, vox)};

%% Frame list: [step, elevation plane counted up to, rotation angle]
frames = [(1:5)' zeros(5,1) zeros(5,1)];
frames = [frames; 6*ones(numel(inY),1) inY' zeros(numel(inY),1)];
frames = [frames; 7*ones(120,1) zeros(120,1) (0:3:357)'];
names  = [compose('step%d', (1:5)'); compose('count_%03d', (1:numel(inY))'); compose('rot_%03d', (1:120)')];

[Xm, Zm, Ym] = meshgrid(x, z, y);
for f = 1:size(frames, 1)
    s = frames(f,1);  kc = frames(f,2);  rot = frames(f,3);
    fig = figure('Color', 'w', 'Units', 'pixels', 'Position', [0 0 1920 1080], 'Visible', 'off', ...
                 'InvertHardcopy', 'off', 'PaperPositionMode', 'auto');
    ax = axes(fig, 'Units', 'pixels', 'Position', [90 260 960 760]);  hold(ax, 'on');
    az = az0 + rot;  el = el0;
    if s <= 6
        % the three planes through the lesion centre, on the back walls of the box
        if s == 1, W = V; else, W = Vr; end
        wv = -sign([sind(az)*cosd(el), -cosd(az)*cosd(el), -sind(el)]);  wv(wv == 0) = -1;
        wall = [lim(1, 1 + (wv(1) > 0)), lim(2, 1 + (wv(2) > 0)), lim(3, 1 + (wv(3) > 0))];   % [x y z]
        P = {reshape(W(kz,:,:), nx, ny), reshape(W(:,kx,:), nz, ny), W(:,:,ky)};
        if s == 4, Mk = L0.mask; else, Mk = L.mask; end
        Mp = {reshape(Mk(kz,:,:), nx, ny), reshape(Mk(:,kx,:), nz, ny), Mk(:,:,ky)};
        for w = 1:3
            idx = min(max(round((P{w} - cl(1))/(cl(2) - cl(1))*255) + 1, 1), 256);  idx(~isfinite(P{w})) = 1;
            rgb = reshape(cmap(idx(:), :), [size(P{w}) 3]);  rgb(repmat(isnan(P{w}), 1, 1, 3)) = 0.86;
            switch w
                case 1, [Yg, Xg] = meshgrid(y, x);  surface(ax, Xg, Yg, wall(3) + 0*Xg, rgb, 'EdgeColor', 'none', 'FaceColor', 'texturemap', 'FaceLighting', 'none');
                case 2, [Yg, Zg] = meshgrid(y, z);  surface(ax, wall(1) + 0*Zg, Yg, Zg, rgb, 'EdgeColor', 'none', 'FaceColor', 'texturemap', 'FaceLighting', 'none');
                case 3, [Xg, Zg] = meshgrid(x, z);  surface(ax, Xg, wall(2) + 0*Zg, Zg, rgb, 'EdgeColor', 'none', 'FaceColor', 'texturemap', 'FaceLighting', 'none');
            end
            if s >= 4                                                   % the boundary on each plane, white
                switch w
                    case 1, C = contourc(y, x, double(Mp{w}), [0.5 0.5]);
                    case 2, C = contourc(y, z, double(Mp{w}), [0.5 0.5]);
                    case 3, C = contourc(x, z, double(Mp{w}), [0.5 0.5]);
                end
                j = 1;
                while j < size(C, 2)
                    n = C(2,j);  bb = C(1, j+1:j+n);  aa = C(2, j+1:j+n);  j = j + n + 1;
                    switch w
                        case 1, plot3(ax, aa, bb, wall(3)*ones(1, n), 'w-', 'LineWidth', 2.2);
                        case 2, plot3(ax, wall(1)*ones(1, n), bb, aa, 'w-', 'LineWidth', 2.2);
                        case 3, plot3(ax, bb, wall(2)*ones(1, n), aa, 'w-', 'LineWidth', 2.2);
                    end
                end
            end
            if s == 3                                                   % the fitted sphere cut by each plane, dashed
                fc = F.c - c;  th = linspace(0, 2*pi, 200);             % sphere centre [z x y] from the lesion centre
                switch w
                    case 1, d = fc(1);  r = sqrt(max(F.R^2 - d^2, 0));  plot3(ax, fc(2) + r*cos(th), fc(3) + r*sin(th), wall(3) + 0*th, 'k--', 'LineWidth', 2.2);
                    case 2, d = fc(2);  r = sqrt(max(F.R^2 - d^2, 0));  plot3(ax, wall(1) + 0*th, fc(3) + r*cos(th), fc(1) + r*sin(th), 'k--', 'LineWidth', 2.2);
                    case 3, d = fc(3);  r = sqrt(max(F.R^2 - d^2, 0));  plot3(ax, fc(2) + r*cos(th), wall(2) + 0*th, fc(1) + r*sin(th), 'k--', 'LineWidth', 2.2);
                end
            end
        end
    end
    % surfaces in 3-D
    shade = {'FaceLighting', 'gouraud', 'AmbientStrength', 0.45, 'DiffuseStrength', 0.75, 'SpecularStrength', 0.35, 'SpecularExponent', 15, 'EdgeColor', 'none'};
    if s == 2                                                           % the reverberation patches that were removed
        Sf = isosurface(Xm, Zm, Ym, smooth3(double(L.reverb.mask), 'box', 3), 0.5);
        patch(ax, 'Vertices', Sf.vertices(:, [1 3 2]), 'Faces', Sf.faces, 'FaceColor', [0.55 0.55 0.55], 'FaceAlpha', 0.45, shade{:});
    elseif s == 3                                                       % the fitted sphere
        [sx, sy, sz] = sphere(48);  fc = F.c - c;
        surf(ax, fc(2) + F.R*sx, fc(3) + F.R*sy, fc(1) + F.R*sz, 'FaceColor', [0.2 0.2 0.2], 'FaceAlpha', 0.18, 'EdgeColor', [0.15 0.15 0.15], 'EdgeAlpha', 0.35);
    elseif s == 4
        Sf = isosurface(Xm, Zm, Ym, smooth3(double(L0.mask), 'gaussian', [5 5 5], 1.2), 0.5);
        patch(ax, 'Vertices', Sf.vertices(:, [1 3 2]), 'Faces', Sf.faces, 'FaceColor', lesionCol, 'FaceAlpha', 0.85, shade{:});
    elseif s == 5
        Sf = isosurface(Xm, Zm, Ym, smooth3(double(L.mask), 'gaussian', [5 5 5], 1.2), 0.5);
        patch(ax, 'Vertices', Sf.vertices(:, [1 3 2]), 'Faces', Sf.faces, 'FaceColor', lesionCol, shade{:});
        Sf = isosurface(Xm, Zm, Ym, double(L0.mask & ~L.mask), 0.5);   % what the trim cut off
        patch(ax, 'Vertices', Sf.vertices(:, [1 3 2]), 'Faces', Sf.faces, 'FaceColor', [1 0.25 1], shade{:});
    elseif s == 6                                                       % the lesion built up plane by plane
        Mc = L.mask;  Mc(:, :, kc+1:end) = false;
        Sf = isosurface(Xm, Zm, Ym, smooth3(double(Mc), 'gaussian', [5 5 5], 1.2), 0.5);
        if ~isempty(Sf.vertices)                                        % the first plane or two are too thin to show
            patch(ax, 'Vertices', Sf.vertices(:, [1 3 2]), 'Faces', Sf.faces, 'FaceColor', lesionCol, shade{:});
        end
        patch(ax, lim(1, [1 2 2 1]), y(kc)*[1 1 1 1], lim(3, [1 1 2 2]), [1 0.85 0], 'FaceAlpha', 0.25, 'EdgeColor', [0.85 0.6 0], 'LineWidth', 2);
    elseif s == 7                                                       % the result, as in the paper
        Sf = isosurface(Xm, Zm, Ym, smooth3(double(L.mask), 'gaussian', [7 7 7], 1.8), 0.5);
        patch(ax, 'Vertices', Sf.vertices(:, [1 3 2]), 'Faces', Sf.faces, 'FaceColor', lesionCol, shade{:});
    end
    % axes: absolute positions in mm on the ticks
    if s == 7, lx = [-9 9]; ly = [-9 9]; lz = [-9 9]; else, lx = lim(1,:); ly = lim(2,:); lz = lim(3,:); end
    set(ax, 'ZDir', 'reverse', 'Projection', 'orthographic', 'Color', 'w', 'XLim', lx, 'YLim', ly, 'ZLim', lz, ...
        'DataAspectRatio', [1 1 1], 'FontSize', 15, 'FontName', FONT, 'LineWidth', 1, 'Box', 'on', 'BoxStyle', 'back', ...
        'XColor', [0.15 0.15 0.15], 'YColor', [0.15 0.15 0.15], 'ZColor', [0.15 0.15 0.15]);
    view(ax, az, el);  axis(ax, 'vis3d');
    tz = (ceil((c(1) + lz(1))/10):floor((c(1) + lz(2))/10))*10;  tx = (ceil((c(2) + lx(1))/5):floor((c(2) + lx(2))/5))*5;
    ty = (ceil((c(3) + ly(1))/10):floor((c(3) + ly(2))/10))*10;
    set(ax, 'XTick', tx - c(2), 'XTickLabel', compose('%g', tx + 0), 'YTick', ty - c(3), 'YTickLabel', compose('%g', ty + 0), ...
        'ZTick', tz - c(1), 'ZTickLabel', compose('%g', tz + 0));
    xlabel(ax, 'lateral (mm)');  ylabel(ax, 'elevation (mm)');  zlabel(ax, 'depth (mm)');
    camlight(ax, -35, 40, 'infinite');  camlight(ax, 'headlight');
    % colour bar for the planes
    if s <= 6
        cax = axes(fig, 'Units', 'pixels', 'Position', [1070 420 1 1], 'Visible', 'off');
        colormap(cax, cmap);  clim(cax, cl);
        cb = colorbar(cax, 'Units', 'pixels', 'Position', [1075 380 22 480], 'Ticks', 1:0.5:4.5, 'FontSize', 14, 'FontName', FONT);
        ylabel(cb, 'shear wave speed (m/s)', 'FontSize', 15, 'FontName', FONT);
    end

    % right-hand panel: the steps, the current one in blue, and its numbers
    tx_ = axes(fig, 'Units', 'pixels', 'Position', [1230 60 660 980], 'Visible', 'off', 'XLim', [0 1], 'YLim', [0 1]);
    text(tx_, 0, 0.985, 'Lesion volume  ·  FASTER-AIR, CIRS 049 Type III', 'FontSize', 22, 'FontWeight', 'bold', 'FontName', FONT, 'Color', [0.10 0.14 0.22]);
    for k = 1:6
        if k == min(s, 6) && s < 7, col = [0.16 0.42 0.80]; fw = 'bold'; elseif k < s, col = [0.25 0.25 0.25]; fw = 'normal'; else, col = [0.62 0.62 0.62]; fw = 'normal'; end
        text(tx_, 0, 0.92 - 0.052*(k-1), sprintf('%d   %s', k, steps{k}), 'FontSize', 19, 'FontWeight', fw, 'FontName', FONT, 'Color', col);
    end
    if s <= 6
        text(tx_, 0, 0.555, info{s}, 'FontSize', 16, 'FontName', FONT, 'Color', [0.2 0.2 0.2], 'VerticalAlignment', 'top');
    end
    if s == 6
        % the plane being counted: depth x lateral, lesion voxels tinted, boundary white
        ia = axes(fig, 'Units', 'pixels', 'Position', [1300 110 310 310]);
        P = Vr(:, :, kc);  idx = min(max(round((P - cl(1))/(cl(2) - cl(1))*255) + 1, 1), 256);  idx(~isfinite(P)) = 1;
        rgb = reshape(cmap(idx(:), :), [size(P) 3]);  rgb(repmat(isnan(P), 1, 1, 3)) = 0.86;
        image(ia, x + c(2), z + c(1), rgb);  hold(ia, 'on');
        contour(ia, x + c(2), z + c(1), double(L.mask(:, :, kc)), [0.5 0.5], 'w-', 'LineWidth', 2.2);
        axis(ia, 'image');  set(ia, 'FontSize', 13, 'FontName', FONT, 'YDir', 'reverse', 'Box', 'on');
        xlabel(ia, 'lateral (mm)');  ylabel(ia, 'depth (mm)');
        title(ia, sprintf('elevation %.2f mm: %d voxels', y(kc) + c(3), nnz(L.mask(:, :, kc))), 'FontSize', 14, 'FontWeight', 'normal');
        n = nnz(L.mask(:, :, 1:kc));
        text(tx_, 0, 0.465, sprintf('%s voxels x %.4f mm^3 = %.1f mm^3', num2str(n), vox, n*vox), 'FontSize', 21, 'FontWeight', 'bold', 'FontName', FONT, 'Color', [0.10 0.14 0.22]);
    end
    if s == 7
        text(tx_, 0, 0.56, sprintf('%.1f mm^3', L.volume_mm3), 'FontSize', 44, 'FontWeight', 'bold', 'FontName', FONT, 'Color', [0.10 0.14 0.22]);
        text(tx_, 0, 0.485, sprintf('lesion volume, %s voxels  ·  sphere-equivalent diameter %.2f mm', num2str(nnz(L.mask)), L.diameter_mm), 'FontSize', 16, 'FontName', FONT, 'Color', [0.3 0.3 0.3]);
        text(tx_, 0, 0.40, sprintf('%.2f \\pm %.2f m/s', L.sws.value, L.sws.std), 'FontSize', 34, 'FontWeight', 'bold', 'FontName', FONT, 'Color', [0.10 0.14 0.22]);
        text(tx_, 0, 0.34, sprintf('shear wave speed, median over the lesion core (%d mm in)', L.sws.coreMm), 'FontSize', 16, 'FontName', FONT, 'Color', [0.3 0.3 0.3]);
        text(tx_, 0, 0.24, sprintf('linear stage, same inclusion:  %.0f mm^3,  %.2f m/s', stage.volume_mm3, stage.speed_median_mps), 'FontSize', 17, 'FontName', FONT, 'Color', [0.2 0.2 0.2]);
        text(tx_, 0, 0.19, sprintf('nominal:  10 mm sphere = %.0f mm^3,  %.2f m/s', 4/3*pi*5^3, stage.nominal_mps), 'FontSize', 17, 'FontName', FONT, 'Color', [0.2 0.2 0.2]);
    end
    print(fig, fullfile(out, [names{f} '.png']), '-dpng', '-r0');
    close(fig);
    if mod(f, 20) == 0 || f <= 5, fprintf('frame %d of %d\n', f, size(frames, 1)); end
end
fprintf('Wrote %d frames to %s\n', size(frames, 1), out);
