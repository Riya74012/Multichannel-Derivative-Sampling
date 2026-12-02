clear; close all; clc;
rng(10);
% Image reconstruction in V(phi), phi(x,y) = sinc(x+y) exp(-pi(x-y)^2)
imageFile = 'cameraman.tif';
Ncoef = 17;
maxIter = 50;
relax = 0.25;
RUN_NOISE_EXAMPLE = true;
RUN_JITTER_EXAMPLE = true;
noiseSNRdB = 40;
jitterRho = 0.02;
SAVE_FIGURES = false;

alpha = 0.27;
beta = 0.59;
yshift = 0.25;
r = 1; s = 2;
m = 1; n = 2;

% Coefficients
I0 = imread(imageFile);
if ndims(I0) == 3, I0 = rgb2gray(I0); end
I0 = rescale(double(I0));
Ccoef = flipud(rescale(imresize(I0,[Ncoef Ncoef],'bicubic')));
p = -floor(Ncoef/2):ceil(Ncoef/2)-1;

%Grid, generator and target
L = 12;
N = 384;
h = 2*L/N;
xg = (-N/2:N/2-1)*h;
w = (-N/2:N/2-1)/(N*h);
[WX,WY] = meshgrid(w);
[XG,YG] = meshgrid(xg);

M.xg = xg;
M.dA = h^2;
M.phiHat = 0.5*(abs(WX+WY) <= 1).*exp(-(pi/4)*(WX-WY).^2);

E = exp(-2i*pi*p(:)*w);
Fhat = M.phiHat.*(E.'*Ccoef*E);
Ftrue = ift(Fhat,M.dA);
mask = XG >= p(1) & XG <= p(end) & YG >= p(1) & YG <= p(end);

M.D = zeros(N,N,(r+1)*(s+1));
c = 0;
for k = 0:r
    for l = 0:s
        c = c + 1;
        M.D(:,:,c) = (2i*pi*WX).^k.*(2i*pi*WY).^l;
    end
end

margin = 1.5;
lo = p(1) - margin;
hi = p(end) + margin;
M.X = alpha*(ceil(lo/alpha):floor(hi/alpha));
M.Y = yshift + beta*(ceil((lo-yshift)/beta):floor((hi-yshift)/beta));

[M.Px,Vx] = hermite_operators(xg,M.X,m,r);
[M.Py,Vy] = hermite_operators(xg,M.Y,n,s);

M.bins = N*h;
G = periodize(M.phiHat.^2,M.bins);
M.G = max(G,max(1e-14,1e-12*max(G(:))));

fprintf('Samples: %d x %d\n',numel(M.X),numel(M.Y));
fprintf('Hermite matrix condition number: %.6e\n',cond(Vx)*cond(Vy));
fprintf('Gramian min/max: %.6e / %.6e\n',min(M.G(:)),max(M.G(:)));

names = {'Noise-free'};
data = {sample_derivatives(Fhat,M.X,M.Y,M)};

if RUN_NOISE_EXAMPLE
    W = randn(size(data{1}));
    noise = norm(data{1}(:))*10^(-noiseSNRdB/20)*W/norm(W(:));
    names{end+1} = sprintf('Noise %.0f dB',noiseSNRdB);
    data{end+1} = data{1} + noise;
end

if RUN_JITTER_EXAMPLE
    Xj = M.X + jitterRho*alpha*(2*rand(size(M.X))-1);
    Yj = M.Y + jitterRho*beta*(2*rand(size(M.Y))-1);
    names{end+1} = sprintf('Jitter %.0f%%',100*jitterRho);
    data{end+1} = sample_derivatives(Fhat,Xj,Yj,M);
end

[PX,PY] = meshgrid(p);
Iref = interp2(xg,xg,Ftrue,PX,PY,'spline',0);
dataRange = max(Iref(:)) - min(Iref(:));

nCases = numel(names);
Errors = zeros(maxIter,nCases);
[PSNR,SSIM] = deal(zeros(nCases,1));
images = cell(1,nCases);

for j = 1:nCases
    fprintf('\n%s\n',names{j});
    [Frec,Errors(:,j)] = reconstruct(data{j},Ftrue,mask,M,relax,maxIter);
    images{j} = interp2(xg,xg,Frec,PX,PY,'spline',0);
    PSNR(j) = 10*log10(dataRange^2/mean((Iref(:)-images{j}(:)).^2));
    SSIM(j) = ssim(images{j},Iref,'DynamicRange',dataRange);
end
Irec = images{1};

fprintf('\nRelative image error: %.6e\n',norm(Iref(:)-Irec(:))/norm(Iref(:)));
fprintf('Coefficient/target mismatch: %.6e\n',norm(Ccoef(:)-Iref(:))/norm(Ccoef(:)));
fprintf('Metric data range: %.6e\n\n',dataRange);

ResultsTable = table(names(:),Errors(end,:).',PSNR,SSIM, ...
    'VariableNames',{'Case','RelativeL2Error','PSNR_dB','SSIM'});
disp(ResultsTable);

%% Figures
fig1 = figure('Color','w','Position',[60 80 1250 320]);
panels = {Iref, Irec, abs(Iref-Irec)};
labels = {'(a)','(b)','(c)'};
for j = 1:3
    subplot(1,3,j);
    imagesc(p,p,panels{j});
    axis image xy;
    title(labels{j});
    xlabel('p'); ylabel('q');
    set(gca,'FontSize',14,'LineWidth',1);
end
colorbar;
sgtitle(['Image reconstruction in V(\phi),  ', ...
    '\phi(x,y)=sinc(x+y)e^{-\pi(x-y)^2}']);
if SAVE_FIGURES, save_figure(fig1,'Image_Reconstruction_Main'); end

fig2 = figure('Color','w');
semilogy(1:maxIter,Errors,'LineWidth',3);
grid on; box on;
xlabel('Iteration');
ylabel('Relative L_2 reconstruction error');
title('Image reconstruction convergence and robustness');
legend(names,'Location','best');
set(gca,'FontSize',14,'LineWidth',1);
xlim([1 maxIter]);
if SAVE_FIGURES, save_figure(fig2,'Image_Reconstruction_Convergence'); end

function [f,err] = reconstruct(target,Ftrue,mask,M,relax,maxIter)
f = zeros(size(Ftrue));
err = zeros(maxIter,1);
for iter = 1:maxIter
    res = target - sample_derivatives(ft(f,M.dA),M.X,M.Y,M);
    H = zeros(size(f));
    c = 0;
    for k = 1:numel(M.Px)
        for l = 1:numel(M.Py)
            c = c + 1;
            H = H + M.Py{l}*res(:,:,c).'*M.Px{k}.';
        end
    end
    PHhat = M.phiHat.*periodize(ft(H,M.dA).*M.phiHat,M.bins)./M.G;
    f = f + relax*ift(PHhat,M.dA);
    err(iter) = norm(Ftrue(mask)-f(mask))/norm(Ftrue(mask));
    if iter == 1 || mod(iter,5) == 0 || iter == maxIter
        fprintf('Iteration %3d : relative L2 error = %.6e\n',iter,err(iter));
    end
end
end

function S = sample_derivatives(Fhat,X,Y,M)
[Xq,Yq] = meshgrid(X,Y);
S = zeros(numel(X),numel(Y),size(M.D,3));
for c = 1:size(M.D,3)
    F = ift(M.D(:,:,c).*Fhat,M.dA);
    S(:,:,c) = interp2(M.xg,M.xg,F,Xq,Yq,'spline',0).';
end
end

function [P,V] = hermite_operators(g,X,m,r)
degree = (m+1)*(r+1)-1;
t = (X(1:m+1)-X(1))/(X(m+1)-X(1));
V = zeros(degree+1);
for i = 1:m+1
    for k = 0:r
        for a = k:degree
            V((i-1)*(r+1)+k+1,a+1) = factorial(a)/factorial(a-k)*t(i)^(a-k);
        end
    end
end
P = repmat({zeros(numel(g),numel(X))},1,r+1);
count = zeros(numel(g),1);
for i = 1:m:numel(X)-m
    len = X(i+m) - X(i);
    in = find(g >= X(i) & g <= X(i+m));
    u = (g(in) - X(i))/len;
    basis = (u(:).^(0:degree))/V;
    for k = 0:r
        P{k+1}(in,i:i+m) = P{k+1}(in,i:i+m) + len^k*basis(:,k+1:r+1:end);
    end
    count(in) = count(in) + 1;
end
for k = 1:r+1
    P{k} = P{k}./max(count,1);
end
end

function P = periodize(A,b)
n = size(A,1)/b;
S = sum(sum(reshape(A,b,n,b,n),2),4);
P = repmat(reshape(S,b,b),n,n);
end

function F = ft(f,dA)
F = fftshift(fft2(ifftshift(f)))*dA;
end

function f = ift(F,dA)
f = real(fftshift(ifft2(ifftshift(F))))/dA;
end

function save_figure(fig,name)
exportgraphics(fig,[name '.pdf'],'ContentType','vector');
exportgraphics(fig,[name '.png'],'Resolution',300);
end
